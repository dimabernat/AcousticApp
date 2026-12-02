package com.droneacoustic.detector.audio

import org.junit.Assert.assertEquals
import org.junit.Test

class AudioMathTest {
    @Test fun silenceHasFloorLevel() {
        val result = AudioMath.measure(ShortArray(100), 100, 100)
        assertEquals(0f, result.rms, 0.00001f)
        assertEquals(-120f, result.dbfs, 0.00001f)
    }

    @Test fun fullScaleSignalIsNearZeroDbfs() {
        val result = AudioMath.measure(ShortArray(100) { Short.MAX_VALUE }, 100, 100)
        assertEquals(1f, result.peak, 0.001f)
        assertEquals(0f, result.dbfs, 0.01f)
    }
}
