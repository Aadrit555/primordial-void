package dev.primordialvoid.paper;

import org.joml.Quaternionf;
import org.joml.Vector3f;

/**
 * Pure 3D line-display transform math mirroring Python `line_math.py`.
 *
 * A BlockDisplay transforms the unit cube [0, 1]^3 via:
 *   v' = translation + rotate(leftRotation, scale * v)
 * The centering offset (-thickness/2, -thickness/2, 0) MUST be rotated by
 * the same quaternion so the beam stays centered along p1 -> p2.
 */
public final class LineTransform {
    public record Result(
        Vector3f origin,
        Vector3f translation,
        Quaternionf leftRotation,
        Vector3f scale,
        boolean degenerate
    ) {}

    private LineTransform() {}

    public static Quaternionf quatFromZToDir(float dx, float dy, float dz) {
        double len = Math.sqrt((double) dx * dx + (double) dy * dy + (double) dz * dz);
        if (len <= 1e-12) {
            return new Quaternionf(0f, 0f, 0f, 1f);
        }
        float ux = (float) (dx / len);
        float uy = (float) (dy / len);
        float uz = (float) (dz / len);

        if (uz > 1.0f - 1e-6f) {
            return new Quaternionf(0f, 0f, 0f, 1f);
        }
        if (uz < -1.0f + 1e-6f) {
            // 180 deg around +Y maps +Z -> -Z cleanly
            return new Quaternionf(0f, 1f, 0f, 0f);
        }
        return new Quaternionf(-uy, ux, 0f, 1.0f + uz).normalize();
    }

    public static Result lineTransform(Vector3f p1, Vector3f p2, float thickness) {
        float dx = p2.x - p1.x;
        float dy = p2.y - p1.y;
        float dz = p2.z - p1.z;
        float length = (float) Math.sqrt((double) dx * dx + (double) dy * dy + (double) dz * dz);
        float half = thickness * 0.5f;

        if (length <= 1e-6f) {
            return new Result(
                new Vector3f(p1),
                new Vector3f(-half, -half, -half),
                new Quaternionf(0f, 0f, 0f, 1f),
                new Vector3f(thickness, thickness, thickness),
                true
            );
        }

        Quaternionf rot = quatFromZToDir(dx, dy, dz);
        Vector3f offset = new Vector3f(-half, -half, 0f);
        rot.transform(offset);
        return new Result(
            new Vector3f(p1),
            offset,
            rot,
            new Vector3f(thickness, thickness, length),
            false
        );
    }
}
