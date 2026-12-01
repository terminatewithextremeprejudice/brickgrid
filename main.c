/*
 * A CPU software ray tracer that renders a voxelized sphere built on the
 * brickgrid hierarchy (brickgrid.c). The sphere is filled as solid voxels
 * in a BrickGrid chunk; every pixel ray is traced through the L0 top grid ->
 * L1 brickgrid -> L2 brickmap DDA chain (bg_trace) and the first solid voxel
 * is shaded (Lambert, entry-face normal) and drawn.
 *
 * D toggles a DEBUG state: a GPU post-pass renders the hierarchy bounds on
 * top of the traced frame — one wireframe cube per brickgrid slot (L1, red,
 * empty slots included) and an inset wireframe cube per brickmap (L2,
 * green). Drawn with raylib 3D primitives into a render texture; no
 * raycasting involved.
 */
#include <raylib.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "brickgrid.h"

#define WIN_W 840
#define WIN_H 680
#define WIN_TITLE "brickgrid"

/* scene layout — the chunk occupies world [0,W]x[0,H]x[0,D], so chunk-local
 * == world. y is up. Two scenes are defined: the DNA double helix (active,
 * bg_generate_spiral in a 16x128x16 chunk) and the solid sphere (kept:
 * build_sphere + build_palette, 48^3 chunk). The camera orbits the scene
 * center, wheel zooms.                                                    */
#define SPIRAL_W 16   /* helix chunk dims — bg_generate_spiral is composed  */
#define SPIRAL_H 128  
#define SPIRAL_D 16
#define SPIR_C   8.0f /* helix column axis, x and z (chunk center)          */
#define CAM_D0 100.0f /* default orbit radius: frames the 128-voxel helix   */
#define CAM_MIN 3.0f  /* inner zoom clamp: inside the helix, between strands */
#define CAM_MAX 300.0f
#define S     48      /* (sphere scene) chunk side, divisible by BG_BM=8    */
#define SPH_C 23.5f   /* (sphere scene) sphere center, on a voxel center    */
#define SPH_R 18.0f   /* (sphere scene) sphere radius in voxels             */
#define CAM_D 42.0f   /* (sphere scene) camera distance from sphere center  */

/* a warm 32-step vertical ramp.
 * (sphere-scene palette; the helix builds its own in bg_generate_spiral) */
static void __attribute__((unused))
build_palette (BrickGrid *g)
{
	for (int i = 0; i < 32; i++) {
		float t = (float) i / 31.0f;
		g->palette[3 * i + 0] = (uint8_t) (232 - 52 * t);
		g->palette[3 * i + 1] = (uint8_t) (126 - 30 * t);
		g->palette[3 * i + 2] = (uint8_t) ( 92 + 48 * t);
	}
}

/* fill a sphere of radius SPH_R centered on the chunk center as solid voxels.
 * Kept for the alternative 48^3 sphere scene; the helix is the default.   */
static void __attribute__((unused))
build_sphere (BrickGrid *g)
{
	for (int z = 0; z < S; z++)
		for (int y = 0; y < S; y++)
			for (int x = 0; x < S; x++) {
				float dx = (x + 0.5f) - SPH_C;
				float dy = (y + 0.5f) - SPH_C;
				float dz = (z + 0.5f) - SPH_C;
				if (dx * dx + dy * dy + dz * dz <= SPH_R * SPH_R) {
					int ci = (int) ((y + 0.5f) * 31.0f / S);   /* ramp by height */
					if (ci < 0) ci = 0;
					if (ci > 31) ci = 31;
					bg_set_voxel (g, x, y, z, true, ci);
				}
			}
}

/* entry-face normal; h.face: 0..5 = -X +X -Y +Y -Z +Z                    */
static void
face_normal (int face, float n[3])
{
	n[0] = n[1] = n[2] = 0.0f;
	switch (face) {
	case 0:  n[0] = -1.0f; break;
	case 1:  n[0] =  1.0f; break;
	case 2:  n[1] = -1.0f; break;
	case 3:  n[1] =  1.0f; break;
	case 4:  n[2] = -1.0f; break;
	case 5:  n[2] =  1.0f; break;
	}
}

static float
vlen (const float v[3])
{
	return sqrtf (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

static Color
shade (const float n[3], const uint8_t rgb[3])
{
	/* fixed key light from up / left / camera-side */
	float L[3] = { -0.4f, 0.8f, -0.6f };
	float il = 1.0f / vlen (L);
	L[0] *= il; L[1] *= il; L[2] *= il;

	float ndl = n[0] * L[0] + n[1] * L[1] + n[2] * L[2];
	if (ndl < 0.0f) ndl = 0.0f;

	float k = 0.18f + 0.82f * ndl;
	return (Color) { (unsigned char) (rgb[0] * k),
	                 (unsigned char) (rgb[1] * k),
	                 (unsigned char) (rgb[2] * k), 255 };
}

int
main (void)
{
	InitWindow (WIN_W, WIN_H, WIN_TITLE);
	SetTargetFPS (60);

	/* build the voxel scene once: the DNA double helix in its 16x128x16
	 * chunk. bg_generate_spiral composes strands + rungs + base disc,
	 * builds the banded palette, and unloads every brickmap — the first
	 * frames render LODs while bg_stream_frame "uploads" 4 brickmaps per
	 * frame (the §3.2.1 feedback loop). The alternative sphere scene:
	 * bg_create({S,S,S}); build_palette(g); build_sphere(g);
	 * bg_recompute_lod(g);                                            */
	BrickGrid *g = bg_create ((const int [3]) { SPIRAL_W, SPIRAL_H, SPIRAL_D });
	if (!g)
		return 1;
	bg_generate_spiral (g);

	/* visible-voxel accounting, shown as an overlay:
	 *   total_solid — "how many voxels are there": the solid voxels in the
	 *                 scene (constant for the life of the chunk)
	 *   rendered    — "how many are being rendered": the DISTINCT solid
	 *                 voxels this frame's rays actually resolved to, i.e.
	 *                 the visible surface from the current camera angle
	 *                 (interior voxels are solid but occluded, so they are
	 *                 never counted). A per-frame seen[] bitmap over the
	 *                 chunk gives O(1) dedupe.                         */
	int  nvox        = bg_voxel_count (g);        /* 16*128*16 voxel slots   */
	int  total_solid = bg_count_solid (g);        /* solid voxels in scene   */
	unsigned char *seen = (unsigned char *) calloc ((size_t) nvox, 1);

	Image img = GenImageColor (WIN_W, WIN_H, BLACK);
	Texture2D tex = LoadTextureFromImage (img);
	SetTextureFilter (tex, TEXTURE_FILTER_POINT);

	/* DEBUG state (D key): the bounds overlay renders into a render
	 * texture on top of the traced frame. Created lazily on first
	 * enable — an unused debug mode costs nothing.                   */
	bool debug = false;
	RenderTexture2D rtx = { 0 };

	/* orbit camera: yaw/pitch around the helix column midpoint, wheel zoom.
	 * Pitch is clamped away from the poles so the up vector stays defined,
	 * and zoom is clamped to [CAM_MIN, CAM_MAX] — the software tracer has
	 * no near plane, so going inside the chunk is fine.              */
	float yaw = 0.0f;
	float pitch = 0.0f;
	float dist = CAM_D0;
	float center[3] = { SPIR_C, (float) SPIRAL_H / 2.0f, SPIR_C };
	float fov = 0.9f;    /* half-height of the frustum at z = 1 */

	while (!WindowShouldClose ()) {
		/* mouse: left-drag orbits, wheel zooms */
		if (IsMouseButtonDown (MOUSE_BUTTON_LEFT)) {
			Vector2 md = GetMouseDelta ();
			yaw   += md.x * 0.008f;
			pitch -= md.y * 0.008f;
			if (pitch >  1.45f) pitch =  1.45f;
			if (pitch < -1.45f) pitch = -1.45f;
		}
		/* proportional step: ~10% of the current distance per notch —
		 * stays fine when you're deep inside the helix, snappy far out */
		dist += GetMouseWheelMoveV ().y * dist * 0.1f;
		if (dist < CAM_MIN) dist = CAM_MIN;
		if (dist > CAM_MAX) dist = CAM_MAX;

		/* d: toggle DEBUG state — brickgrid + brickmap bounds overlay */
		if (IsKeyPressed (KEY_D)) {
			debug = !debug;
			if (debug && rtx.id == 0)
				rtx = LoadRenderTexture (WIN_W, WIN_H);
			TraceLog (LOG_INFO, "DEBUG %s", debug ? "ON" : "OFF");
		}

		/* camera basis for this frame: position on the orbit sphere, then
		 * an orthonormal fwd/right/upv frame aimed at the center. Screen
		 * right is +x and screen up is +y when looking down +z, matching
		 * the original head-on convention.                               */
		float cp = cosf (pitch), sp = sinf (pitch);
		float sy = sinf (yaw),   cy = cosf (yaw);
		float cam[3] = { center[0] + dist * cp * sy,
		                 center[1] + dist * sp,
		                 center[2] + dist * cp * cy };
		float fwd[3] = { center[0] - cam[0], center[1] - cam[1], center[2] - cam[2] };
		{
			float il = 1.0f / vlen (fwd);
			fwd[0] *= il; fwd[1] *= il; fwd[2] *= il;
		}
		float right[3] = { fwd[2], 0.0f, -fwd[0] };    /* up x fwd, up=(0,1,0) */
		{
			float il = 1.0f / vlen (right);
			right[0] *= il; right[1] *= il; right[2] *= il;
		}
		float upv[3] = { fwd[1] * right[2] - fwd[2] * right[1],
		                 fwd[2] * right[0] - fwd[0] * right[2],
		                 fwd[0] * right[1] - fwd[1] * right[0] };   /* fwd x right */

		BeginDrawing ();
		ClearBackground (SKYBLUE);

		bg_reset_stats (g);
		bg_stream_frame (g);    /* §3.2.1: "upload" up to 4 brickmaps this frame */
		int rendered = 0;       /* distinct solid voxels resolved this frame    */
		memset (seen, 0, (size_t) nvox);
		unsigned char *px = (unsigned char *) img.data;
		for (int y = 0; y < WIN_H; y++) {
			for (int x = 0; x < WIN_W; x++) {
				/* pixel -> ndc ray (y up), then to world (== chunk-local) */
				float nx = (2.0f * (x + 0.5f) / WIN_W - 1.0f) * (WIN_W / (float) WIN_H) * fov;
				float ny = (1.0f - 2.0f * (y + 0.5f) / WIN_H) * fov;

				float o[3] = { cam[0], cam[1], cam[2] };
				float d[3] = { fwd[0] + nx * right[0] + ny * upv[0],
				               fwd[1] + nx * right[1] + ny * upv[1],
				               fwd[2] + nx * right[2] + ny * upv[2] };
				float idl = 1.0f / vlen (d);
				d[0] *= idl; d[1] *= idl; d[2] *= idl;

				Color c;
				RayHit h;
				if (bg_trace (g, o, d, &h)) {
					/* mark this ray's resolved voxel in the per-frame seen[]
					 * bitmap so each visible voxel counts once (a face seen by
					 * 1000 pixels is still 1 voxel). h.voxel is the true voxel
					 * for full-detail hits; for a still-unloaded (LOD) brickmap
					 * it is that brickmap's center voxel — a single stand-in.   */
					int idx = h.voxel[0] + g->dims[0] * (h.voxel[1] + g->dims[1] * h.voxel[2]);
					if (idx >= 0 && idx < nvox && !seen[idx]) {
						seen[idx] = 1;
						rendered++;
					}

					/* shade from the entry face, blended toward the helix tube
					 * normal so the strands read as round while the silhouette
					 * stays blocky. The strands wrap the column axis (SPIR_C,
					 * *, SPIR_C), so the tube normal is the horizontal radial
					 * from that axis. Rungs can sit on the axis itself, where
					 * the radial degenerates — fall back to the plain face.   */
					float fn[3], rn[3], n[3];
					face_normal (h.face, fn);
					rn[0] = (h.voxel[0] + 0.5f) - SPIR_C;
					rn[1] = 0.0f;
					rn[2] = (h.voxel[2] + 0.5f) - SPIR_C;
					if (vlen (rn) < 0.5f) {
						n[0] = fn[0]; n[1] = fn[1]; n[2] = fn[2];
					} else {
						float ir = 1.0f / vlen (rn);
						rn[0] *= ir; rn[2] *= ir;
						n[0] = fn[0] * 0.25f + rn[0] * 0.75f;
						n[1] = fn[1] * 0.25f;
						n[2] = fn[2] * 0.25f + rn[2] * 0.75f;
					}
					float inl = 1.0f / vlen (n);
					n[0] *= inl; n[1] *= inl; n[2] *= inl;

					uint8_t rgb[3] = { h.rgb[0], h.rgb[1], h.rgb[2] };
					c = shade (n, rgb);
				} else {
					c = (Color) { 18, 22, 30, 255 };    /* dark space */
				}

				int i = (y * WIN_W + x) * 4;
				px[i + 0] = c.r;
				px[i + 1] = c.g;
				px[i + 2] = c.b;
				px[i + 3] = 255;
			}
		}

		UpdateTexture (tex, img.data);

		/* DEBUG state: a post-pass on the GPU that draws the hierarchy
		 * bounds on top of the traced frame — no raycasting, just
		 * primitive draws into a render texture with the same camera.
		 * L1: one wireframe cube per brickgrid slot, red (empty slots
		 * included). L2: one inset wireframe cube per brickmap, green
		 * (it nests inside its red slot, so both read at once).      */
		if (debug && rtx.id) {
			Camera c3d = {
				(Vector3) { cam[0], cam[1], cam[2] },
				(Vector3) { upv[0], upv[1], upv[2] },
				(Vector3) { center[0], center[1], center[2] },
				2.0f * atanf (fov) * (180.0f / 3.14159265f), /* == tracer's vfov */
				CAMERA_PERSPECTIVE
			};
			BeginMode3D (c3d);
			BeginTextureMode (rtx);
			ClearBackground ((Color) { 0, 0, 0, 0 });  /* transparent: only lines draw */
			{
				const float INSET = 0.3f;              /* green sits inside its red slot */
				int n = bg_cell_count (g);
				for (int i = 0; i < n; i++) {
					float p[3];
					bool has_bm;
					bg_cell_bounds (g, i, p, &has_bm);
					DrawCubeWiresV ((Vector3) { p[0], p[1], p[2] },
					                (Vector3) { (float) BG_BM, (float) BG_BM, (float) BG_BM },
					                RED);
					if (has_bm) {
						float s = (float) BG_BM - 2.0f * INSET;
						DrawCubeWiresV ((Vector3) { p[0] + INSET, p[1] + INSET, p[2] + INSET },
						                (Vector3) { s, s, s },
						                GREEN);
					}
				}
			}
			EndTextureMode ();
			EndMode3D ();
		}

		BeginMode2D ((Camera2D) { (Vector2) { 0, 0 }, (Vector2) { 0, 0 }, 0.0f, 1.0f });
		DrawTextureRec (tex, (Rectangle) { 0, 0, (float) WIN_W, (float) WIN_H },
		                (Vector2) { 0, 0 }, WHITE);
		EndMode2D ();

		DrawText (TextFormat ("%d FPS", GetFPS ()), 10, 10, 20, RAYWHITE);

		char stats[128];
		bg_stats (g, stats, sizeof stats);
		DrawText (stats, 10, 34, 14, SKYBLUE);
		DrawText ("drag: orbit    wheel: zoom    d: debug bounds", 10, 52, 14, RAYWHITE);
		DrawText (TextFormat ("voxels %d | rendered %d", total_solid, rendered),
		          10, 76, 14, LIME);
		EndDrawing ();
	}

	bg_free (g);
	UnloadTexture (tex);
	UnloadImage (img);
	free (seen);
	if (rtx.id)
		UnloadRenderTexture (rtx);
	CloseWindow ();
	return 0;
}
