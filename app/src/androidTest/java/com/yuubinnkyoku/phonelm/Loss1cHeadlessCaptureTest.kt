package com.yuubinnkyoku.phonelm

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.UUID
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * loss-1c: dedicated headless debug/instrumentation-only capture of the fixed
 * synthetic QNN HTP backward -> production HVX 8-worker Original Muon + Aux
 * Adam boundary.  Never runs ordinary training and never reads a corpus.
 *
 * This instrumentation test is the only caller of
 * NativeBridge.nativeRunLoss1cHeadlessCapture.  The output root is a fresh
 * private app-sandbox directory ("loss1c") with a fresh single-component run
 * name; the native side restricts the root to this app's private data
 * directory and refuses arbitrary locations, traversal, symlinks and reused
 * destinations.  The test fails on FAILED or a missing result and parses the
 * manifest JSON to validate every status.
 */
@RunWith(AndroidJUnit4::class)
class Loss1cHeadlessCaptureTest {
    @Test
    fun fixedSyntheticQnnHtpBackwardToHvx8WorkerCapture() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        // Runtime DSP asset setup (QNN V81 skel + HVX 8-worker skel extracted
        // to the app-private directory and ADSP_LIBRARY_PATH/PHONELM_QNN_SKEL_DIR
        // set) must happen before the loss-1c JNI call; without it the HTP
        // runtime cannot locate the DSP skels.
        QnnEnvironment.prepare(context)
        // Trusted anchor: the canonical app-private dataDir.  The native side
        // accepts only the exact approved package roots and derives the fixed
        // no_backup/loss1c child under it.  The original root must be under
        // the context dataDir (canonical alias check) before mkdir.
        val anchor = context.dataDir.canonicalPath
        val approvedAnchor = anchor == "/data/user/0/com.yuubinnkyoku.phonelm" ||
            anchor == "/data/data/com.yuubinnkyoku.phonelm"
        assertTrue("ANCHOR_NOT_APPROVED: dataDir canonical anchor is not an approved package root", approvedAnchor)
        val root = File(context.noBackupFilesDir, "loss1c")
        // Compare the canonical child to the fixed LEXICAL child path under the
        // canonical anchor (before mkdir).  Comparing two canonicalized paths
        // would let a symlink within the app resolve both sides to the same
        // target and hide the alias.
        val canonicalChild = root.canonicalPath
        val expectedLexicalChild = File(anchor, "no_backup/loss1c").absolutePath
        assertTrue(
            "TEST_ALIAS_MISMATCH: canonical child must equal the fixed lexical no_backup/loss1c under the anchor",
            canonicalChild == expectedLexicalChild && canonicalChild.startsWith(anchor + "/"),
        )
        assertTrue("output root must be created fresh", root.mkdirs() || root.isDirectory)
        val name = "run-" + UUID.randomUUID().toString()
        val report = NativeBridge.nativeRunLoss1cHeadlessCapture(anchor, name)
        assertTrue("report must contain status: $report", report.contains("status="))
        if (report.contains("status=FAILED")) {
            assertTrue("failure report must carry a sanitized reason code: $report", report.contains("reason="))
        }
        assertTrue(
            "capture must succeed (not FAILED): $report",
            report.contains("status=SUCCESS") && !report.contains("status=FAILED"),
        )
        val manifestFile = File(root, "$name/manifest.json")
        assertTrue("manifest must exist at $manifestFile", manifestFile.isFile)
        val manifest = JSONObject(manifestFile.readText())
        assertEquals("loss1c.headless_capture.v1", manifest.getString("schema"))
        val flags = manifest.getJSONObject("flags")
        assertFalse("host_only must be false on device", flags.getBoolean("host_only"))
        assertTrue("qnn_evidence must be true on device", flags.getBoolean("qnn_evidence"))
        assertTrue("qnn_comparison must be true on device", flags.getBoolean("qnn_comparison"))
        assertTrue("synthetic_only must be true", flags.getBoolean("synthetic_only"))
        assertFalse("numerical_terminal must be false", flags.getBoolean("numerical_terminal"))
        val adapter = manifest.getJSONObject("capture_adapter")
        assertTrue("instance_only", adapter.getBoolean("instance_only"))
        assertFalse("production_hook", adapter.getBoolean("production_hook"))
        val steps = manifest.getJSONArray("steps")
        assertEquals("exactly 2 steps", 2, steps.length())
        var tensors = 0
        for (i in 0 until steps.length()) {
            val step = steps.getJSONObject(i)
            assertEquals("step index", i + 1, step.getInt("step"))
            val status = step.getJSONObject("status")
            assertTrue("step ok", status.getBoolean("ok"))
            assertTrue("step published", status.getBoolean("published"))
            assertFalse("step failed", status.getBoolean("failed"))
            assertFalse("step capture_failed", status.getBoolean("capture_failed"))
            assertEquals("rpc_status", 0, status.getInt("rpc_status"))
            assertFalse("fallback", status.getBoolean("fallback"))
            assertTrue("output_finite", status.getBoolean("output_finite"))
            assertFalse("update_error", status.getBoolean("update_error"))
            assertTrue("health_ok", status.getBoolean("health_ok"))
            assertTrue("candidate_valid", status.getBoolean("candidate_valid"))
            assertTrue("post_state_recorded", status.getBoolean("post_state_recorded"))
            val qnn = step.getJSONObject("qnn")
            assertTrue("qnn prepared", qnn.getBoolean("prepared"))
            assertTrue("qnn executed (all 8 examples)", qnn.getBoolean("executed"))
            assertTrue("qnn app_read_validated (all 8)", qnn.getBoolean("app_read_validated"))
            assertTrue("input_finite", qnn.getBoolean("input_finite"))
            assertTrue("target_finite", qnn.getBoolean("target_finite"))
            assertTrue("parameters_finite", qnn.getBoolean("parameters_finite"))
            assertEquals("example_count", 8, qnn.getInt("example_count"))
            for (key in listOf("example_loss_finite", "example_gradient_finite", "example_output_finite")) {
                val arr = qnn.getJSONArray(key)
                assertEquals("$key size", 8, arr.length())
                for (j in 0 until arr.length()) assertTrue("$key[$j]", arr.getBoolean(j))
            }
            assertTrue("batch_loss_finite", qnn.getBoolean("batch_loss_finite"))
            assertTrue("batch_gradient_finite", qnn.getBoolean("batch_gradient_finite"))
            assertTrue("updated_state_finite (all four states)", qnn.getBoolean("updated_state_finite"))
            assertEquals("backend", "QNN_HTP+HVX_W8", qnn.getString("backend"))
            val hvx = step.getJSONObject("hvx")
            assertEquals("hvx rpc_status", 0, hvx.getInt("rpc_status"))
            assertFalse("hvx fallback", hvx.getBoolean("fallback"))
            assertTrue("hvx output_finite", hvx.getBoolean("output_finite"))
            assertEquals("hvx kernel_status", 0, hvx.getInt("kernel_status"))
            assertEquals("hvx worker_count", 8, hvx.getInt("worker_count"))
            assertEquals("hvx worker_count_dim", 8, hvx.getInt("worker_count_dim"))
            assertEquals("hvx ns_steps", 5, hvx.getInt("ns_steps"))
            assertTrue("hvx worker_identity_ok", hvx.getBoolean("worker_identity_ok"))
            assertTrue("hvx ok", hvx.getBoolean("ok"))
            tensors += step.getJSONArray("tensors").length()
        }
        assertEquals("exactly 60 captured tensors", 60, tensors)
    }
}
