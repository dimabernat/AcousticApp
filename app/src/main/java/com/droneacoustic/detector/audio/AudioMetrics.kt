package com.droneacoustic.detector.audio

data class AudioMetrics(
    val rms: Float,
    val peak: Float,
    val dbfs: Float,
    val samplesCaptured: Long
)

object AudioMath {
    fun measure(samples: ShortArray, count: Int, totalSamples: Long): AudioMetrics {
        if (count <= 0) return AudioMetrics(0f, 0f, -120f, totalSamples)
        var sumSquares = 0.0
        var peak = 0.0
        for (i in 0 until count) {
            val value = samples[i].toDouble() / 32768.0
            sumSquares += value * value
            peak = maxOf(peak, kotlin.math.abs(value))
        }
        val rms = kotlin.math.sqrt(sumSquares / count).toFloat()
        val dbfs = if (rms <= 1e-6f) -120f else (20.0 * kotlin.math.log10(rms.toDouble())).toFloat()
        return AudioMetrics(rms, peak.toFloat(), dbfs, totalSamples)
    }
}
