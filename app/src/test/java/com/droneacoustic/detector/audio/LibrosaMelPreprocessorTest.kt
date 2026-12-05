package com.droneacoustic.detector.audio

import com.droneacoustic.detector.inference.LibrosaMelPreprocessor
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class LibrosaMelPreprocessorTest {
    @Test fun outputHasDesktopModelShapeAndFiniteValues() {
        val input = FloatArray(LibrosaMelPreprocessor.WINDOW_SAMPLES) { i ->
            (0.2 * kotlin.math.sin(2.0 * Math.PI * 440.0 * i / 16_000.0)).toFloat()
        }
        val output = LibrosaMelPreprocessor.compute(input)
        assertEquals(64 * 126, output.size)
        assertTrue(output.all { it.isFinite() })
        assertTrue(output.any { kotlin.math.abs(it) > 1e-5f })
    }

    @Test fun rejectsWrongAudioWindowSize() {
        try {
            LibrosaMelPreprocessor.compute(FloatArray(16_000))
            throw AssertionError("Expected IllegalArgumentException")
        } catch (_: IllegalArgumentException) {
            // Expected: the desktop classifier always receives a 2-second window.
        }
    }
}
