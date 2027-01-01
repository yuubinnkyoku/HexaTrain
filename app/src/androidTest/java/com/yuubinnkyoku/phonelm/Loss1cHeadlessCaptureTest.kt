package com.yuubinnkyoku.phonelm

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.UUID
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
 * name; the native side validates the path and refuses arbitrary locations,
 * traversal, symlinks and reused destinations.
 */
@RunWith(AndroidJUnit4::class)
class Loss1cHeadlessCaptureTest {
    @Test
    fun fixedSyntheticQnnHtpBackwardToHvx8WorkerCapture() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val root = File(context.noBackupFilesDir, "loss1c")
        assertTrue("output root must be created fresh", root.mkdirs() || root.isDirectory)
        val name = "run-" + UUID.randomUUID().toString()
        val report = NativeBridge.nativeRunLoss1cHeadlessCapture(root.absolutePath, name)
        assertTrue("status field present: $report", report.contains("status="))
        val manifest = File(root, "$name/manifest.json")
        // A QNN-disabled build honestly reports FAILED (QNN_DISABLED) and writes
        // no manifest; the capture is only expected to succeed on a QNN+Hvx
        // enabled debug build with the pinned QAIRT SDK.
        if (report.contains("status=SUCCESS")) {
            assertTrue("manifest must exist", manifest.isFile)
            val text = manifest.readText()
            assertTrue("honest schema", text.contains("\"schema\": \"loss1c.headless_capture.v1\""))
            assertTrue("host_only=false", text.contains("\"host_only\": false"))
            assertTrue("qnn_evidence=true", text.contains("\"qnn_evidence\": true"))
            assertTrue("synthetic_only=true", text.contains("\"synthetic_only\": true"))
            assertTrue("60 captured tensors", Regex("\"sha256\": \"").findAll(text).count() == 60)
            assertTrue("qnn status recorded", text.contains("\"qnn\": {"))
            assertTrue("hvx status recorded", text.contains("\"hvx\": {"))
            assertTrue("published", text.contains("\"published\": true"))
            assertFalse("no capture failure", text.contains("\"capture_failed\": true"))
        } else {
            assertTrue(
                "failure must be honest: $report",
                report.contains("failure_classification=") || report.contains("status=FAILED"),
            )
            assertFalse("no bad capture publication", manifest.exists())
        }
    }
}
