/*
 * A CPU software ray tracer that renders a voxelized sphere built on the
 * brickgrid hierarchy (brickgrid.c). The sphere is filled as solid voxels
 * in a BrickGrid chunk; every pixel ray is traced through the L0 top grid ->
 * L1 brickgrid -> L2 brickmap DDA chain (bg_trace) and the first solid voxel
 * is shaded (Lambert, entry-face normal) and drawn. No reflections yet.
 */
#include <raylib.h>
#include <math.h>
#include "brickgrid.h"

#define WIN_W 800
#define WIN_H 450
#define WIN_TITLE "brickgrid"

/* scene layout — the chunk occupies world [0,S]^3, so chunk-local == world.
 * y is up. The sphere is centered on the chunk center; the camera orbits
 * that center (initial view: in front on -z looking down +z), framing the
 * sphere on screen.                                                      */
#define S     48      /* chunk side in voxels (must be divisible by BG_BM=8)  */
#define SPH_C 23.5f   /* sphere center (chunk center, on a voxel center)     */
#define SPH_R 18.0f   /* sphere radius in voxels                             */
#define CAM_D 42.0f   /* camera distance from the sphere center              */

/* a warm 32-step vertical ramp — the 4bpp banding the thesis uses          */
static void
build_palette (BrickGrid *g)
{
	for (int i = 0; i < 32; i++) {
		float t = (float) i / 31.0f;
		g->palette[3 * i + 0] = (uint8_t) (232 - 52 * t);
		g->palette[3 * i + 1] = (uint8_t) (126 - 30 * t);
		g->palette[3 * i + 2] = (uint8_t) ( 92 + 48 * t);
	}
}

/* fill a sphere of radius SPH_R centered on the chunk center as solid voxels */
static void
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

	/* build the voxel scene once */
	BrickGrid *g = bg_create ((const int [3]) { S, S, S });
	if (!g)
		return 1;
	build_palette (g);
	build_sphere (g);
	bg_recompute_lod (g);
	/* every cell starts loaded (flags==0), so bg_trace descends to L2 voxels */

	Image img = GenImageColor (WIN_W, WIN_H, BLACK);
	Texture2D tex = LoadTextureFromImage (img);
	SetTextureFilter (tex, TEXTURE_FILTER_POINT);

	/* orbit camera: yaw/pitch around the sphere center, wheel zoom.
	 * Initial yaw of PI reproduces the original head-on view (camera on
	 * -z looking +z), so the first frame is identical to before. Pitch
	 * is clamped away from the poles so the up vector stays defined,
	 * and zoom is clamped outside the chunk (half-diagonal ~41.6).      */
	float yaw = 3.14159265358979323846f;
	float pitch = 0.0f;
	float dist = CAM_D;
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
		dist += GetMouseWheelMoveV ().y * 2.0f;
		if (dist < 42.0f) dist = 42.0f;
		if (dist > 140.0f) dist = 140.0f;

		/* camera basis for this frame: position on the orbit sphere, then
		 * an orthonormal fwd/right/upv frame aimed at the center. right
		 * and upv follow the original screen convention (+x right, +y up
		 * when looking down +z), so the initial view is unchanged.        */
		float cp = cosf (pitch), sp = sinf (pitch);
		float sy = sinf (yaw),   cy = cosf (yaw);
		float cam[3] = { SPH_C + dist * cp * sy,
		                 SPH_C + dist * sp,
		                 SPH_C + dist * cp * cy };
		float fwd[3] = { SPH_C - cam[0], SPH_C - cam[1], SPH_C - cam[2] };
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
					/* shade from the entry face, blended toward the true
					 * radial direction so the sphere reads as round while
					 * the silhouette stays blocky                        */
					float fn[3], rn[3], n[3];
					face_normal (h.face, fn);
					rn[0] = (h.voxel[0] + 0.5f) - SPH_C;
					rn[1] = (h.voxel[1] + 0.5f) - SPH_C;
					rn[2] = (h.voxel[2] + 0.5f) - SPH_C;
					float ir = 1.0f / vlen (rn);
					rn[0] *= ir; rn[1] *= ir; rn[2] *= ir;
					n[0] = fn[0] * 0.25f + rn[0] * 0.75f;
					n[1] = fn[1] * 0.25f + rn[1] * 0.75f;
					n[2] = fn[2] * 0.25f + rn[2] * 0.75f;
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
		BeginMode2D ((Camera2D) { (Vector2) { 0, 0 }, (Vector2) { 0, 0 }, 0.0f, 1.0f });
		DrawTextureRec (tex, (Rectangle) { 0, 0, (float) WIN_W, (float) WIN_H },
		                (Vector2) { 0, 0 }, WHITE);
		EndMode2D ();

		DrawText (TextFormat ("%d FPS", GetFPS ()), 10, 10, 20, RAYWHITE);

		char stats[128];
		bg_stats (g, stats, sizeof stats);
		DrawText (stats, 10, 34, 14, SKYBLUE);
		DrawText ("drag: orbit    wheel: zoom", 10, 52, 14, RAYWHITE);
		EndDrawing ();
	}

	bg_free (g);
	UnloadTexture (tex);
	UnloadImage (img);
	CloseWindow ();
	return 0;
}
