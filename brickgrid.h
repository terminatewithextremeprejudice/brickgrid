/* brickgrid — minimal CPU PoC of the voxel hierarchy from
 * "Real-time Ray tracing and Editing of Large Voxel Scenes"
 * (Thijs van Wingerden, Utrecht University, 2015).
 *
 * Hierarchy (thesis §3.1), top -> bottom:
 *   L0  top grid    1 bit per cell, cell spans 4x4x4 brickgrid cells (§3.4)
 *   L1  brickgrid   1 cell per 8x8x8 slot, holds pool index + flags (§3.1.2)
 *   L2  brickmap    512-bit solid mask + 4bpp color + 3B LOD color (§3.1.1)
 *
 * Ray tracing: one Amanatides-Woo 3DDDA walk per level; a level is only
 * descended into for content-bearing cells, and if the ray grazes a
 * content-bearing cell the walk simply continues (§3.3, appendix A).
 *
 * The streaming feedback loop of §3.2.1 is simulated on the CPU:
 * "unloaded" brickmaps render with their LOD color and enqueue themselves
 * in a feedback buffer; a per-frame budget "uploads" them.
 */
#ifndef BRICKGRID_H
#define BRICKGRID_H

#include <stdint.h>
#include <stdbool.h>

/* hierarchy constants (thesis §3.1, §4.1) */
#define BG_BM       8   /* voxels per side of a brickmap (DB = 8,8,8)          */
#define BG_BMV      (BG_BM * BG_BM * BG_BM)   /* 512 voxels per brickmap       */
#define BG_TOP      4   /* top-level cell spans 4x4x4 brickgrid cells          */
#define BG_PALETTE  256 /* color indices (8-bit per voxel; thesis uses 4-bit)  */

/* brickmap flags (thesis: last byte of the 4-byte grid pointer) */
#define BG_UNLOADED  0x1  /* render with LOD color, enqueue in feedback buffer */
#define BG_REQUESTED 0x2  /* already in the feedback buffer, don't enqueue 2x  */

/* face indices used for shading: -X +X -Y +Y -Z +Z */
#define BG_FACEX 0
#define BG_FACEPX 1
#define BG_FACEY 2
#define BG_FACEPY 3
#define BG_FACEZ 4
#define BG_FACEPZ 5

typedef struct {
    uint64_t solid[8];         /* 512-bit solid mask                            */
    uint8_t  ci[BG_BMV];       /* 512 x 8-bit color indices (1 byte/voxel)      */
    uint8_t  lod[3];           /* LOD color, the 3 bytes in the grid pointer    */
    uint16_t solid_count;      /* popcount(solid); kept for cell/top tests      */
} Brickmap;

typedef struct {
    int32_t  bm;               /* brickmap pool index, or -1 if no brickmap     */
    uint8_t  flags;            /* BG_UNLOADED | BG_REQUESTED                    */
    uint8_t  solid_count;      /* >0 when the cell contains geometry (L1 test)  */
    uint8_t  _pad;
} BgCell;

typedef struct {
    int dims[3];               /* chunk in voxels, e.g. {16,128,16}             */
    int bm_grid[3];            /* brickgrid dims = dims / BG_BM                 */
    int top_grid[3];           /* top grid dims = ceil(bm_grid / BG_TOP)        */

    BgCell   *cells;           /* brickgrid: one cell per 8^3 voxel slot        */
    Brickmap **bms;            /* lazy object pool, one slot per cell (§3.1.4)  */
    uint8_t  *top_solid;       /* per top-cell solid voxel count (L0 test)      */

    uint8_t palette[BG_PALETTE * 3]; /* 64 x RGB8                              */

    /* streaming state (thesis §3.2.1 feedback loop, CPU-side PoC) */
    uint16_t *pending;         /* feedback buffer: brickgrid cell indices       */
    int  pending_n;
    int  pending_cap;
    int  stream_budget;        /* brickmaps "uploaded" per frame                */
    int  loaded_count;         /* brickmaps in "uploaded" state                 */

    /* per-frame stats */
    uint64_t rays, hits, misses, lod_hits;
    uint64_t steps[3];         /* DDA cell tests per level (L0, L1, L2)         */
} BrickGrid;

/* result of a hierarchical trace */
typedef struct {
    bool  hit;
    int   voxel[3];            /* global index of the first solid voxel         */
    int   face;                /* 0..5: entry-face normal (see BG_FACE*)        */
    uint8_t rgb[3];
    bool  via_lod;             /* hit an unloaded brickmap (LOD color)          */
    int   bm_index;            /* brickmap pool index that was hit              */
} RayHit;

/* lifecycle (dims must be divisible by BG_BM) */
BrickGrid *bg_create(const int dims[3]);
void       bg_free(BrickGrid *g);

/* editing (thesis §3.2.2: flip a bit, no reconstruction) */
void  bg_set_voxel(BrickGrid *g, int x, int y, int z, bool solid, int ci);
bool  bg_get_voxel(const BrickGrid *g, int x, int y, int z);
void  bg_voxel_color(const BrickGrid *g, int x, int y, int z, uint8_t rgb[3]);
int   bg_voxel_ci(const BrickGrid *g, int x, int y, int z);
int   bg_count_solid(const BrickGrid *g);
void  bg_recompute_lod(BrickGrid *g);   /* average color per loaded brickmap   */

/* streaming (CPU-side simulation of the thesis feedback loop) */
void bg_unload_all(BrickGrid *g);       /* mark every brickmap unloaded        */
int  bg_stream_frame(BrickGrid *g);     /* "upload" up to stream_budget        */

/* ray tracing: 3DDDA per hierarchy level (thesis §3.3 + appendix A) */
bool bg_trace(BrickGrid *g, const float o[3], const float d[3], RayHit *h);
void bg_reset_stats(BrickGrid *g);

/* demo scene: DNA double helix + base disc + rungs in a 16x128x16 chunk */
void bg_generate_spiral(BrickGrid *g);

/* diagnostics */
void     bg_stats(const BrickGrid *g, char *out, int n); /* one-line summary  */
uint64_t bg_gpu_bytes(const BrickGrid *g);               /* chunk color data  */
int      bg_brickmap_count(const BrickGrid *g);          /* cells w/ content  */
int      bg_brickmaps_loaded(const BrickGrid *g);        /* minus unloaded    */

/* flatten the whole chunk to an RGBA buffer (RGBA per voxel, A=255 when
 * solid, 0 when empty) — the payload for the GPU 3D texture upload */
void     bg_to_rgba(const BrickGrid *g, uint8_t *out);
int      bg_voxel_count(const BrickGrid *g);             /* dims[0]*1*2        */

/* debug overlay: L1/L2 bounds for a wireframe pass on the GPU.
 * bg_cell_bounds gives the world-space box of brickgrid slot i (x
 * fastest; one BG_BM edge per axis) and whether a brickmap sits in
 * it — empty slots still have a bounds box, that's the point.       */
int  bg_cell_count (const BrickGrid *g);
void bg_cell_bounds (const BrickGrid *g, int i, float pos[3],
                     bool *has_brickmap);

#endif /* BRICKGRID_H */
