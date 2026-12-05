package com.droneacoustic.detector.audio

import kotlin.math.*

/** 1024-point Hann-window FFT. Returns positive-frequency magnitudes and peak frequency. */
data class Spectrum(val magnitudes: FloatArray, val peakHz: Float)
object SpectrumAnalyzer {
    const val FFT_SIZE = 1024
    fun analyze(pcm: ShortArray, sampleRate: Int = MicrophoneCapture.SAMPLE_RATE): Spectrum {
        val real = DoubleArray(FFT_SIZE); val imag = DoubleArray(FFT_SIZE)
        val start = maxOf(0, pcm.size - FFT_SIZE)
        val available = minOf(FFT_SIZE, pcm.size)
        for (i in 0 until available) {
            val v = pcm[start + i].toDouble() / 32768.0
            val w = if (available <= 1) 1.0 else 0.5 - 0.5 * cos(2.0 * Math.PI * i / (available - 1))
            real[i] = v * w
        }
        var j = 0
        for (i in 1 until FFT_SIZE) {
            var bit = FFT_SIZE shr 1
            while (j and bit != 0) { j = j xor bit; bit = bit shr 1 }
            j = j xor bit
            if (i < j) { val tr = real[i]; real[i] = real[j]; real[j] = tr; val ti = imag[i]; imag[i] = imag[j]; imag[j] = ti }
        }
        var len = 2
        while (len <= FFT_SIZE) {
            val angle = -2.0 * Math.PI / len; val wr0 = cos(angle); val wi0 = sin(angle)
            for (i in 0 until FFT_SIZE step len) {
                var wr = 1.0; var wi = 0.0
                for (k in 0 until len / 2) {
                    val uR = real[i+k]; val uI = imag[i+k]
                    val vR = real[i+k+len/2] * wr - imag[i+k+len/2] * wi
                    val vI = real[i+k+len/2] * wi + imag[i+k+len/2] * wr
                    real[i+k] = uR + vR; imag[i+k] = uI + vI
                    real[i+k+len/2] = uR - vR; imag[i+k+len/2] = uI - vI
                    val nwr = wr * wr0 - wi * wi0; wi = wr * wi0 + wi * wr0; wr = nwr
                }
            }; len = len shl 1
        }
        val mags = FloatArray(FFT_SIZE / 2) { i -> hypot(real[i], imag[i]).toFloat() / FFT_SIZE }
        var peak = 1; for (i in 2 until mags.size) if (mags[i] > mags[peak]) peak = i
        return Spectrum(mags, peak.toFloat() * sampleRate / FFT_SIZE)
    }
}
