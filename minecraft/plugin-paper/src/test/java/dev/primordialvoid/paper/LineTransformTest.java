package dev.primordialvoid.paper;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.joml.Vector3f;
import org.junit.jupiter.api.Test;

class LineTransformTest {
    private static Vector3f transformCorner(LineTransform.Result tf, float cx, float cy, float cz) {
        Vector3f v = new Vector3f(cx * tf.scale().x, cy * tf.scale().y, cz * tf.scale().z);
        tf.leftRotation().transform(v);
        v.add(tf.origin()).add(tf.translation());
        return v;
    }

    @Test
    void handlesZeroLength() {
        LineTransform.Result tf = LineTransform.lineTransform(
            new Vector3f(1f, 64f, 2f),
            new Vector3f(1f, 64f, 2f),
            0.06f
        );
        assertTrue(tf.degenerate());
    }

    @Test
    void handlesPositiveAndNegativeY() {
        for (float dy : new float[]{5f, -5f}) {
            Vector3f p1 = new Vector3f(0f, 64f, 0f);
            Vector3f p2 = new Vector3f(0f, 64f + dy, 0f);
            LineTransform.Result tf = LineTransform.lineTransform(p1, p2, 0.1f);
            assertFalse(tf.degenerate());
            Vector3f startCenter = transformCorner(tf, 0.5f, 0.5f, 0f);
            Vector3f endCenter = transformCorner(tf, 0.5f, 0.5f, 1f);
            assertEquals(p1.x, startCenter.x, 1e-4f);
            assertEquals(p1.y, startCenter.y, 1e-4f);
            assertEquals(p1.z, startCenter.z, 1e-4f);
            assertEquals(p2.x, endCenter.x, 1e-4f);
            assertEquals(p2.y, endCenter.y, 1e-4f);
            assertEquals(p2.z, endCenter.z, 1e-4f);
        }
    }
}
