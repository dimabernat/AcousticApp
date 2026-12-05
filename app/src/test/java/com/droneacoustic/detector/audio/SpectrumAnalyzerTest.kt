package com.droneacoustic.detector.audio

import org.junit.Assert.assertEquals
import org.junit.Test
import kotlin.math.PI
import kotlin.math.sin

class SpectrumAnalyzerTest {
    @Test fun detectsOneKilohertzToneWithinOneBin() {
        val samples = ShortArray(1024) { i ->
            (12000.0 * sin(2.0 * PI * 1000.0 * i / 16000.0)).toInt().toShort()
        }
        val result = SpectrumAnalyzer.analyze(samples)
        assertEquals(1000f, result.peakHz, 16f)
    }
}
