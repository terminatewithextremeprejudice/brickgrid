/* brickgrid.c — implementation of the voxel hierarchy from
 * "Real-time Ray tracing and Editing of Large Voxel Scenes"
 * (Thijs van Wingerden, Utrecht University, 2015).
 *
 *   L0 top grid   content test per cell; a cell spans BG_TOP^3 brickgrid cells
 *   L1 brickgrid  one cell per 8x8x8 voxel slot: brickmap slot + flags
 *   L2 brickmap   512-bit solid mask + per-voxel color index (thesis §3.1.1)
 *
 * Tracing: one Amanatides-Woo 3DDDA per level (thesis §3.3, appendix A).
 * Streaming: the §3.2.1 feedback loop, simulated on the CPU (unloaded
 * brickmaps render at their LOD color and enqueue themselves).
 */

#include "brickgrid.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* test hook: per-ray level tracing on stderr (bg_debug=1) */
int bg_debug = 0;

/* bound on how many content cells a single ray may clip empty before
 * hitting (a ray crosses at most top_grid[0]+[1]+[2] top cells)         */
#define BG_WALK_MAX 128

/* ================================================================== */
/* helpers                                                            */
/* ================================================================== */

/* flat index into a level grid (x fastest) */
static int
grid_index (const int grid[3], int x, int y, int z)
{
    return x + grid[0] * (y + grid[1] * z);
}

/* number of brickgrid cells in the chunk */
static int
ncells (const BrickGrid *g)
{
    return g->bm_grid[0] * g->bm_grid[1] * g->bm_grid[2];
}

/* local voxel index inside a brickmap, x fastest (thesis §3.1.1) */
static int
local_index (int x, int y, int z)
{
    return x + BG_BM * (y + BG_BM * z);
}

static bool
solid_bit (const Brickmap *bm, int local)
{
    return (bm->solid[local >> 6] >> (local & 63)) & 1u;
}

/* shading face when the ray origin was inside the level box (no true
 * entry face exists): the face opposing the dominant travel direction */
static int
infer_face (const float d[3])
{
    int a = 0;
    if (fabsf(d[1]) > fabsf(d[a])) a = 1;
    if (fabsf(d[2]) > fabsf(d[a])) a = 2;
    return a * 2 + (d[a] > 0.0f ? 0 : 1);
}

/* ================================================================== */
/* generic 3DDDA — Amanatides & Woo (1987), thesis appendix A         */
/* ================================================================== */

typedef bool (*BgCellTest)(const void *ud, int x, int y, int z);

typedef struct {
    int cell[3];    /* grid coords of the first cell that passed the test */
    int face;       /* BG_FACE* the ray crossed to enter the hit cell, or
                      -1 when the origin was inside the level box        */
} DdaHit;

/*
 * Walk a ray through the grid box [0, dims]^3 (in the units of o, d),
 * testing cells in exactly the order the ray enters them and returning
 * the first cell for which `test` is true.
 *
 * `o` may lie anywhere (the camera is usually outside the level box):
 * a slab test finds the true entry point first, so the walk starts from
 * the cell the ray actually enters — never from a corner cell the ray
 * may only graze.
 */
static bool
bg_dda (const float o[3], const float d[3], const int dims[3],
        BgCellTest test, const void *ud, uint64_t *steps, DdaHit *hit)
{
    const float EPS = 1e-7f;

    /* 1. slab test against the level box: miss, or the entry time      */
    float tmin = 0.0f, tmax = INFINITY;
    int   entry_axis = -1;
    for (int a = 0; a < 3; a++) {
        if (d[a] > 0.0f) {
            float t1 = -o[a] / d[a];
            float t2 = ((float)dims[a] - o[a]) / d[a];
            if (t1 > tmin) { tmin = t1; entry_axis = a; }
            if (t2 < tmax) tmax = t2;
        } else if (d[a] < 0.0f) {
            float t1 = ((float)dims[a] - o[a]) / d[a];
            float t2 = -o[a] / d[a];
            if (t1 > tmin) { tmin = t1; entry_axis = a; }
            if (t2 < tmax) tmax = t2;
        } else if (o[a] < 0.0f || o[a] > (float)dims[a]) {
            return false;      /* parallel to an outside plane */
        }
    }
    if (tmin > tmax)
        return false;          /* entered after we already left: miss */

    /* 2. the entry point is inside the box (convexity); its cell is
     *    the first cell tested, entered through the entry face        */
    float e[3];
    for (int a = 0; a < 3; a++)
        e[a] = o[a] + d[a] * tmin;

    int    i[3], step[3];
    float  tmx[3], td[3];
    for (int a = 0; a < 3; a++) {
        if (fabsf(d[a]) < EPS) {
            step[a] = 0;
            tmx[a] = INFINITY;
            td[a] = INFINITY;
        } else {
            step[a] = d[a] > 0.0f ? 1 : -1;
            td[a] = 1.0f / fabsf(d[a]);
        }
        /* the nudge always points along the travel direction, so a
         * boundary-exact entry lands inside the box, not on it       */
        i[a] = (int)floorf(e[a] + (step[a] > 0 ? EPS : step[a] < 0 ? -EPS : 0.0f));

        if (i[a] < 0) i[a] = 0;
        if (i[a] >= dims[a]) i[a] = dims[a] - 1;
        tmx[a] = (step[a] > 0 ? (i[a] + 1 - o[a]) : (o[a] - i[a])) * td[a];
    }

    int face = (entry_axis >= 0)
             ? (entry_axis * 2 + (d[entry_axis] > 0.0f ? 0 : 1))
             : -1;

    /* 3. Amanatides-Woo walk: at most dims[0]+dims[1]+dims[2] faces   */
    for (int guard = 0; guard < dims[0] + dims[1] + dims[2] + 4; guard++) {
        if (steps)
            (*steps)++;
        if (test(ud, i[0], i[1], i[2])) {
            hit->cell[0] = i[0];
            hit->cell[1] = i[1];
            hit->cell[2] = i[2];
            hit->face = face;
            return true;
        }
        int a = (tmx[0] < tmx[1]) ? 0 : 1;
        if (tmx[2] < tmx[a])
            a = 2;
        if (isinf(tmx[a]))
            return false;      /* no further crossings: out of the box */
        i[a] += step[a];
        face = a * 2 + (step[a] > 0 ? 0 : 1);
        tmx[a] += td[a];
        if (i[a] < 0 || i[a] >= dims[a])
            return false;
    }
    return false;
}

static void
hsv_to_rgb (uint8_t rgb[3], float h, float s, float v)
{
    h -= floorf(h);
    float c = v * s;
    float x = c * (1.0f - fabsf(fmodf(h * 6.0f, 2.0f) - 1.0f));
    float m = v - c;
    float r, g, b;
    if (h < 1.0f / 6.0f)      { r = c; g = x; b = 0; }
    else if (h < 2.0f / 6.0f) { r = x; g = c; b = 0; }
    else if (h < 3.0f / 6.0f) { r = 0; g = c; b = x; }
    else if (h < 4.0f / 6.0f) { r = 0; g = x; b = c; }
    else if (h < 5.0f / 6.0f) { r = x; g = 0; b = c; }
    else                      { r = c; g = 0; b = x; }
    rgb[0] = (uint8_t)((r + m) * 255.0f + 0.5f);
    rgb[1] = (uint8_t)((g + m) * 255.0f + 0.5f);
    rgb[2] = (uint8_t)((b + m) * 255.0f + 0.5f);
}

void
bg_to_rgba (const BrickGrid *g, uint8_t *out)
{
    const int W = g->dims[0], H = g->dims[1], D = g->dims[2];
    for (int z = 0; z < D; z++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                /* texture layout: px = x*H + y, py = z (2048x16 RGBA
                 * for the default 16x128x16 chunk)                  */
                int idx = (z * W + x) * H + y;
                uint8_t rgb[3] = { 0, 0, 0 };
                if (bg_get_voxel(g, x, y, z)) {
                    bg_voxel_color(g, x, y, z, rgb);
                    out[4 * idx + 3] = 255;
                } else {
                    out[4 * idx + 3] = 0;
                }
                out[4 * idx + 0] = rgb[0];
                out[4 * idx + 1] = rgb[1];
                out[4 * idx + 2] = rgb[2];
            }
}

/* ================================================================== */
/* per-level predicates                                               */
/* ================================================================== */

/* L0 — top grid: does this top cell contain any solid voxel          */
typedef struct {
    const BrickGrid *g;
    const int *skip;   /* top cells already walked (span clipped empty) */
    int skip_n;
} TopCtx;

static bool
top_test (const void *p, int x, int y, int z)
{
    const TopCtx *t = p;
    int idx = grid_index(t->g->top_grid, x, y, z);
    for (int s = 0; s < t->skip_n; s++)
        if (t->skip[s] == idx)
            return false;
    return t->g->top_solid[idx] > 0;
}

/* L1 — brickgrid: a content-bearing cell inside the span of the L0 hit */
typedef struct {
    const BrickGrid *g;
    int min[3], max[3];
    const int *skip;   /* content cells already tried (L2 clipped them empty) */
    int skip_n;
} CellCtx;

static bool
cell_test (const void *p, int x, int y, int z)
{
    const CellCtx *c = p;
    if (x < c->min[0] || x > c->max[0] ||
        y < c->min[1] || y > c->max[1] ||
        z < c->min[2] || z > c->max[2])
        return false;
    int idx = grid_index(c->g->bm_grid, x, y, z);
    for (int s = 0; s < c->skip_n; s++)
        if (c->skip[s] == idx)
            return false;    /* tried: ray clipped that brickmap empty      */
    return c->g->cells[idx].solid_count > 0;
}

/* L2 — brickmap: the raw 512-bit solid mask (thesis §3.1.1)          */
typedef struct {
    const Brickmap *bm;
} BmCtx;

static bool
bm_test (const void *p, int x, int y, int z)
{
    const BmCtx *c = p;
    return solid_bit(c->bm, local_index(x, y, z));
}

/* ================================================================== */
/* lifecycle                                                          */
/* ================================================================== */

void
bg_free (BrickGrid *g)
{
    if (!g)
        return;
    if (g->bms)
        for (int i = 0; i < ncells(g); i++)
            free(g->bms[i]);
    free(g->bms);
    free(g->cells);
    free(g->top_solid);
    free(g->pending);
    free(g);
}

BrickGrid *
bg_create (const int dims[3])
{
    for (int a = 0; a < 3; a++)
        if (dims[a] <= 0 || dims[a] % BG_BM != 0)
            return NULL;      /* the chunk must tile exactly into brickmaps */

    BrickGrid *g = calloc(1, sizeof *g);
    if (!g)
        return NULL;

    for (int a = 0; a < 3; a++) {
        g->dims[a] = dims[a];
        g->bm_grid[a] = dims[a] / BG_BM;
        g->top_grid[a] = (g->bm_grid[a] + BG_TOP - 1) / BG_TOP;
    }

    int n = ncells(g);
    int ntop = g->top_grid[0] * g->top_grid[1] * g->top_grid[2];

    g->cells = calloc((size_t)n, sizeof *g->cells);
    g->bms = calloc((size_t)n, sizeof *g->bms);
    g->top_solid = calloc((size_t)ntop, sizeof *g->top_solid);
    if (!g->cells || !g->bms || !g->top_solid) {
        bg_free(g);
        return NULL;
    }
    for (int i = 0; i < n; i++)
        g->cells[i].bm = -1;

    g->pending_cap = n;
    g->pending = malloc((size_t)n * sizeof *g->pending);
    if (!g->pending) {
        bg_free(g);
        return NULL;
    }

    g->stream_budget = 4;
    return g;
}

/* ================================================================== */
/* editing 						              */
/* ================================================================== */

void
bg_set_voxel (BrickGrid *g, int x, int y, int z, bool solid, int ci)
{
    if (x < 0 || y < 0 || z < 0 ||
        x >= g->dims[0] || y >= g->dims[1] || z >= g->dims[2])
        return;
    if (ci < 0) ci = 0;
    if (ci >= BG_PALETTE) ci = BG_PALETTE - 1;

    int cx = x / BG_BM, cy = y / BG_BM, cz = z / BG_BM;
    int local = local_index(x % BG_BM, y % BG_BM, z % BG_BM);
    int cidx = grid_index(g->bm_grid, cx, cy, cz);
    int top = grid_index(g->top_grid, cx / BG_TOP, cy / BG_TOP, cz / BG_TOP);

    BgCell *cell = &g->cells[cidx];
    Brickmap *bm = cell->bm >= 0 ? g->bms[cell->bm] : NULL;
    bool was = bm != NULL && solid_bit(bm, local);

    if (solid) {
        if (!bm) {
            bm = calloc(1, sizeof *bm);
            if (!bm)
                return;
            g->bms[cidx] = bm;       /* lazy pool: one slot per cell (§3.1.4) */
            cell->bm = (int32_t)cidx;
        }
        if (was) {                   /* state unchanged: only the color moves */
            bm->ci[local] = (uint8_t)ci;
            return;
        }
        bm->solid[local >> 6] |= 1ull << (local & 63);
        bm->solid_count++;
        if (cell->solid_count < 255) cell->solid_count++;   /* uint8, saturate */

        if (g->top_solid[top] < 255) g->top_solid[top]++;
    } else {
        if (!was)
            return;
        bm->solid[local >> 6] &= ~(1ull << (local & 63));
        bm->solid_count--;
        if (cell->solid_count > 0) cell->solid_count--;
        if (g->top_solid[top] > 0) g->top_solid[top]--;
        if (cell->solid_count == 0)
            cell->flags &= (uint8_t)~(BG_UNLOADED | BG_REQUESTED);
            /* empty again: clear streaming state so a future hit
             * can re-enqueue the cell                            */
    }
    bm->ci[local] = (uint8_t)ci;
}

bool
bg_get_voxel (const BrickGrid *g, int x, int y, int z)
{
    if (x < 0 || y < 0 || z < 0 ||
        x >= g->dims[0] || y >= g->dims[1] || z >= g->dims[2])
        return false;
    BgCell *cell = &g->cells[grid_index(g->bm_grid, x / BG_BM, y / BG_BM, z / BG_BM)];
    if (cell->bm < 0)
        return false;
    return solid_bit(g->bms[cell->bm],
                     local_index(x % BG_BM, y % BG_BM, z % BG_BM));
}

int
bg_voxel_ci (const BrickGrid *g, int x, int y, int z)
{
    if (x < 0 || y < 0 || z < 0 ||
        x >= g->dims[0] || y >= g->dims[1] || z >= g->dims[2])
        return -1;
    BgCell *cell = &g->cells[grid_index(g->bm_grid, x / BG_BM, y / BG_BM, z / BG_BM)];
    if (cell->bm < 0)
        return -1;
    return g->bms[cell->bm]->ci[local_index(x % BG_BM, y % BG_BM, z % BG_BM)];
}

void
bg_voxel_color (const BrickGrid *g, int x, int y, int z, uint8_t rgb[3])
{
    int ci = bg_voxel_ci(g, x, y, z);
    if (ci < 0) {
        rgb[0] = rgb[1] = rgb[2] = 0;
        return;
    }
    rgb[0] = g->palette[3 * ci + 0];
    rgb[1] = g->palette[3 * ci + 1];
    rgb[2] = g->palette[3 * ci + 2];
}

int
bg_count_solid (const BrickGrid *g)
{
    int n = 0;
    for (int i = 0; i < ncells(g); i++) {
        if (g->cells[i].bm < 0)
            continue;
        n += g->bms[g->cells[i].bm]->solid_count;   /* uint16: exact */
    }
    return n;
}

void
bg_recompute_lod (BrickGrid *g)
{
    for (int i = 0; i < ncells(g); i++) {
        BgCell *cell = &g->cells[i];
        if (cell->bm < 0)
            continue;
        Brickmap *bm = g->bms[cell->bm];
        if (bm->solid_count == 0) {
            bm->lod[0] = bm->lod[1] = bm->lod[2] = 0;
            continue;
        }
        unsigned long r = 0, gg = 0, b = 0;
        for (int v = 0; v < BG_BMV; v++) {
            if (!solid_bit(bm, v))
                continue;
            int ci = bm->ci[v];
            r += g->palette[3 * ci + 0];
            gg += g->palette[3 * ci + 1];
            b += g->palette[3 * ci + 2];
        }
        bm->lod[0] = (uint8_t)(r / bm->solid_count);
        bm->lod[1] = (uint8_t)(gg / bm->solid_count);
        bm->lod[2] = (uint8_t)(b / bm->solid_count);
    }
}

/* ================================================================== */
/* streaming 						              */
/* ================================================================== */

void
bg_unload_all (BrickGrid *g)
{
    for (int i = 0; i < ncells(g); i++)
        g->cells[i].flags = BG_UNLOADED;   /* clears BG_REQUESTED too */
    g->pending_n = 0;
    g->loaded_count = 0;
}

int
bg_stream_frame (BrickGrid *g)
{
    int done = 0;
    while (done < g->stream_budget && g->pending_n > 0) {
        int slot = g->pending[--g->pending_n];    /* LIFO: most recent first */
        BgCell *cell = &g->cells[slot];
        cell->flags &= (uint8_t)~(BG_UNLOADED | BG_REQUESTED);
        if (cell->solid_count > 0)
            g->loaded_count++;
        done++;
    }
    return done;
}

bool
bg_trace (BrickGrid *g, const float o[3], const float d[3], RayHit *h)
{
    const int bmdims[3] = { BG_BM, BG_BM, BG_BM };
    DdaHit h0, h1, h2;

    g->rays++;

    /* debug hook for tests: set bg_debug=1 to trace each level on stderr */
    if (bg_debug)
        fprintf (stderr, "ray o=(%.2f,%.2f,%.2f) d=(%.3f,%.3f,%.3f)\n",
                 o[0], o[1], o[2], d[0], d[1], d[2]);

    /* ---- L0 + L1 + L2: nested walk (thesis §3.3, appendix A).
     *      Each level walks its cells in the order the ray enters them;
     *      a cell the ray clips through its empty region is remembered
     *      and the walk continues past it. Safe: any voxel in an
     *      earlier-entered cell lies closer along the ray than any
     *      voxel in a later one, so the first cell whose walk hits a
     *      solid voxel yields the true first hit.
     *
     *      L0 top cell -> L1 brickmaps of its 4^3 span -> L2 voxels  */
    {
        const float S0 = (float)(BG_TOP * BG_BM);
        float o0[3] = { o[0] / S0, o[1] / S0, o[2] / S0 };
        float d0[3] = { d[0] / S0, d[1] / S0, d[2] / S0 };
        const float S1 = (float)BG_BM;
        float o1[3] = { o[0] / S1, o[1] / S1, o[2] / S1 };
        float d1[3] = { d[0] / S1, d[1] / S1, d[2] / S1 };

        int tried0[BG_WALK_MAX];      /* top cells whose span clipped empty */
        int tried0_n = 0;

        for (;;) {
            /* ---- L0: next content top cell along the ray -------------- */
            TopCtx tc = { g, tried0, tried0_n };
            if (!bg_dda(o0, d0, g->top_grid, top_test, &tc, &g->steps[0], &h0)) {
                if (bg_debug) fprintf (stderr, "  L0: no more content top cells -> MISS\n");
                goto miss;
            }
            if (bg_debug)
                fprintf (stderr, "  L0: top cell %d,%d,%d face %d\n",
                         h0.cell[0], h0.cell[1], h0.cell[2], h0.face);
            int tidx = grid_index(g->top_grid, h0.cell[0], h0.cell[1], h0.cell[2]);

            /* ---- L1: content brickmaps of this top cell's span -------- */
            int tried1[BG_TOP * BG_TOP * BG_TOP];   /* brickmaps L2 clipped */
            int tried1_n = 0;

            for (;;) {
                CellCtx cc = { g, { 0, 0, 0 }, { 0, 0, 0 }, tried1, tried1_n };
                for (int a = 0; a < 3; a++) {
                    cc.min[a] = h0.cell[a] * BG_TOP;
                    cc.max[a] = cc.min[a] + BG_TOP - 1;
                    if (cc.max[a] >= g->bm_grid[a])
                        cc.max[a] = g->bm_grid[a] - 1;
                }
                if (!bg_dda(o1, d1, g->bm_grid, cell_test, &cc, &g->steps[1], &h1))
                    break;    /* span exhausted: advance the L0 walk        */

                int cidx = grid_index(g->bm_grid, h1.cell[0], h1.cell[1], h1.cell[2]);
                BgCell *cell = &g->cells[cidx];
                if (bg_debug)
                    fprintf (stderr, "  L1: cell %d,%d,%d (idx %d, solid %d, tried %d)\n",
                             h1.cell[0], h1.cell[1], h1.cell[2], cidx,
                             cell->solid_count, tried1_n);

                /* ---- LOD path (thesis §3.2.1): an unloaded brickmap
                 *      renders at its LOD color and feeds the loop     */
                if (cell->flags & BG_UNLOADED) {
                    if (!(cell->flags & BG_REQUESTED) && g->pending_n < g->pending_cap) {
                        cell->flags |= BG_REQUESTED;
                        g->pending[g->pending_n++] = (uint16_t)cidx;
                    }
                    const Brickmap *bm = g->bms[cell->bm];
                    h->hit = true;
                    h->via_lod = true;
                    h->bm_index = cell->bm;
                    h->voxel[0] = h1.cell[0] * BG_BM + BG_BM / 2;
                    h->voxel[1] = h1.cell[1] * BG_BM + BG_BM / 2;
                    h->voxel[2] = h1.cell[2] * BG_BM + BG_BM / 2;
                    h->face = h1.face >= 0 ? h1.face : infer_face(d);
                    h->rgb[0] = bm->lod[0];
                    h->rgb[1] = bm->lod[1];
                    h->rgb[2] = bm->lod[2];
                    g->hits++;
                    g->lod_hits++;
                    return true;
                }

                /* ---- L2: brickmap voxels (raw 512-bit mask, §3.1.1) -- */
                {
                    const Brickmap *bm = g->bms[cell->bm];
                    BmCtx bc = { bm };
                    float o2[3] = { o[0] - h1.cell[0] * BG_BM,
                                    o[1] - h1.cell[1] * BG_BM,
                                    o[2] - h1.cell[2] * BG_BM };
                    if (!bg_dda(o2, d, bmdims, bm_test, &bc, &g->steps[2], &h2)) {
                        if (bg_debug) fprintf (stderr, "  L2: clipped cell %d,%d,%d empty -> next\n", h1.cell[0], h1.cell[1], h1.cell[2]);
                        tried1[tried1_n++] = cidx;   /* clipped: next brickmap */
                        continue;
                    }
                }

                {
                    const Brickmap *bm = g->bms[cell->bm];
                    int local = local_index(h2.cell[0], h2.cell[1], h2.cell[2]);
                    int ci = bm->ci[local];
                    h->hit = true;
                    h->via_lod = false;
                    h->bm_index = cell->bm;
                    h->voxel[0] = h1.cell[0] * BG_BM + h2.cell[0];
                    h->voxel[1] = h1.cell[1] * BG_BM + h2.cell[1];
                    h->voxel[2] = h1.cell[2] * BG_BM + h2.cell[2];
                    h->face = h2.face >= 0 ? h2.face : infer_face(d);
                    h->rgb[0] = g->palette[3 * ci + 0];
                    h->rgb[1] = g->palette[3 * ci + 1];
                    h->rgb[2] = g->palette[3 * ci + 2];
                    g->hits++;
                    return true;
                }
            }

            /* whole span clipped empty: remember it, continue the L0 walk */
            if (bg_debug)
                fprintf (stderr, "  span %d,%d,%d clipped empty -> next top cell\n",
                         h0.cell[0], h0.cell[1], h0.cell[2]);
            if (tried0_n >= BG_WALK_MAX)
                goto miss;    /* safety valve: no sane walk clips that many */
            tried0[tried0_n++] = tidx;
        }
    }

miss:
    g->misses++;
    return false;
}

/* ================================================================== */
/* spiral   	 						      */
/* ================================================================== */

void
bg_generate_spiral (BrickGrid *g)
{
    const int W = g->dims[0], H = g->dims[1], D = g->dims[2];
    if (W != 16 || H != 128 || D != 16)
        return;    /* the demo scene is composed for the default chunk */

    const int CX = W / 2, CZ = D / 2;    /* the column axis */
    const int CI_BASE = 56, CI_RUNG = 57;   /* ramp 0..55, base 56, rung 57 */

    /* palette: a banded HSV ramp 0..55 (the 4bpp look, thesis §3.1.3) */
    for (int i = 0; i < 56; i++)
        hsv_to_rgb(&g->palette[3 * i], (float)i / 56.0f, 0.80f, 0.95f);
    g->palette[3 * CI_BASE + 0] = 74;
    g->palette[3 * CI_BASE + 1] = 88;
    g->palette[3 * CI_BASE + 2] = 112;
    g->palette[3 * CI_RUNG + 0] = 236;
    g->palette[3 * CI_RUNG + 1] = 222;
    g->palette[3 * CI_RUNG + 2] = 190;

    /* base disc: a 2-voxel-thick slab, radius ~6.8                    */
    for (int y = 0; y < 2; y++)
        for (int z = 0; z < D; z++)
            for (int x = 0; x < W; x++) {
                float dx = x + 0.5f - CX, dz = z + 0.5f - CZ;
                if (dx * dx + dz * dz <= 46.0f)
                    bg_set_voxel(g, x, y, z, true, CI_BASE);
            }

    /* two strands of a double helix (DNA), y = 4..125                 */
    for (int y = 4; y <= 125; y++) {
        float ang = (float)y * 0.29f;
        int ci = (y * 56) / 126;    /* 0..55 along the height */

        float ax = CX + 5.2f * cosf(ang);
        float az = CZ + 5.2f * sinf(ang);
        float bx = CX - 5.2f * cosf(ang);   /* the opposite strand */
        float bz = CZ - 5.2f * sinf(ang);

        int x0 = (int)floorf(ax - 0.5f), z0 = (int)floorf(az - 0.5f);
        int x1 = (int)floorf(bx - 0.5f), z1 = (int)floorf(bz - 0.5f);
        for (int dx = 0; dx < 2; dx++)
            for (int dz = 0; dz < 2; dz++) {
                bg_set_voxel(g, x0 + dx, y, z0 + dz, true, ci);
                bg_set_voxel(g, x1 + dx, y, z1 + dz, true, ci);
            }

        /* rungs (base pairs) every 5 levels, along the chord          */
        if (y % 5 == 0)
            for (int k = 1; k <= 4; k++) {
                float t = (float)k / 5.0f;
                int px = (int)floorf(ax + (bx - ax) * t + 0.5f);
                int pz = (int)floorf(az + (bz - az) * t + 0.5f);
                bg_set_voxel(g, px, y, pz, true, CI_RUNG);
            }
    }

    bg_recompute_lod(g);
    bg_unload_all(g);    /* everything streams in over the first frames */
}

/* ================================================================== */
/* stats  							      */
/* ================================================================== */

void
bg_reset_stats (BrickGrid *g)
{
    g->rays = g->hits = g->misses = g->lod_hits = 0;
    g->steps[0] = g->steps[1] = g->steps[2] = 0;
}

void
bg_stats (const BrickGrid *g, char *out, int n)
{
    double rays = (double)g->rays;
    double hr = g->rays > 0 ? 100.0 * (double)g->hits / rays : 0.0;
    double s0 = g->rays > 0 ? (double)g->steps[0] / rays : 0.0;
    double s1 = g->rays > 0 ? (double)g->steps[1] / rays : 0.0;
    double s2 = g->rays > 0 ? (double)g->steps[2] / rays : 0.0;
    int loaded = 0, total = 0;
    for (int i = 0; i < ncells(g); i++) {
        if (g->cells[i].solid_count > 0) {
            total++;
            if (!(g->cells[i].flags & BG_UNLOADED))
                loaded++;
        }
    }
    snprintf(out, (size_t)n,
             "rays %llu | hit %.1f%% | steps/ray L0 %.2f L1 %.2f L2 %.2f"
             " | bms %d/%d pending %d budget %d",
             (unsigned long long)g->rays, hr, s0, s1, s2,
             loaded, total, g->pending_n, g->stream_budget);
}

uint64_t
bg_gpu_bytes (const BrickGrid *g)
{
    return (uint64_t)g->dims[0] * g->dims[1] * g->dims[2] * 4u;
}

int
bg_brickmap_count (const BrickGrid *g)
{
    int n = 0;
    for (int i = 0; i < ncells(g); i++)
        if (g->cells[i].solid_count > 0)
            n++;
    return n;
}

int
bg_brickmaps_loaded (const BrickGrid *g)
{
    int n = 0;
    for (int i = 0; i < ncells(g); i++)
        if (g->cells[i].solid_count > 0 && !(g->cells[i].flags & BG_UNLOADED))
            n++;
    return n;
}

int
bg_voxel_count (const BrickGrid *g)
{
    return g->dims[0] * g->dims[1] * g->dims[2];
}

/* ================================================================== */
/* debug overlay: L1/L2 bounds for the wireframe pass                */
/* ================================================================== */

int
bg_cell_count (const BrickGrid *g)
{
    return ncells(g);
}

void
bg_cell_bounds (const BrickGrid *g, int i, float pos[3], bool *has_brickmap)
{
    int ix = i % g->bm_grid[0];
    int iy = (i / g->bm_grid[0]) % g->bm_grid[1];
    int iz = i / (g->bm_grid[0] * g->bm_grid[1]);
    pos[0] = (float)(ix * BG_BM);
    pos[1] = (float)(iy * BG_BM);
    pos[2] = (float)(iz * BG_BM);
    if (has_brickmap)
        *has_brickmap = g->cells[i].bm >= 0;
}
