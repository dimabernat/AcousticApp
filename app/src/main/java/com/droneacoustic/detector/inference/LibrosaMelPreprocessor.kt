package com.droneacoustic.detector.inference

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Android implementation of the feature pipeline in the original desktop classifier.py.
 * Input: exactly 2 seconds of mono float PCM at 16 kHz, normalized to [-1, 1].
 * Output: row-major [1, 1, 64, 126] float32 tensor data.
 *
 * Parameters mirror librosa.feature.melspectrogram defaults used by the desktop app:
 * n_fft=1024, hop_length=256, n_mels=64, fmin=20, fmax=8000,
 * Slaney mel scale and Slaney area normalization, centered constant padding,
 * power=2, power_to_db(ref=max, top_db=80), then per-window standardization.
 */
object LibrosaMelPreprocessor {
    const val SAMPLE_RATE = 16_000
    const val FFT_SIZE = 1_024
    const val HOP_LENGTH = 256
    const val MEL_BANDS = 64
    const val WINDOW_SAMPLES = 32_000
    const val FRAME_COUNT = 126

    private val melFilters: Array<DoubleArray> by lazy { buildMelFilters() }

    fun compute(audio: FloatArray): FloatArray {
        require(audio.size == WINDOW_SAMPLES) {
            "Expected $WINDOW_SAMPLES samples (2 seconds at 16 kHz), got ${audio.size}"
        }
        val filters = melFilters
        val mel = Array(MEL_BANDS) { DoubleArray(FRAME_COUNT) }
        val real = DoubleArray(FFT_SIZE)
        val imag = DoubleArray(FFT_SIZE)
        val power = DoubleArray(FFT_SIZE / 2 + 1)

        for (frame in 0 until FRAME_COUNT) {
            val center = frame * HOP_LENGTH
            for (i in 0 until FFT_SIZE) {
                val sourceIndex = center + i - FFT_SIZE / 2
                val sample = if (sourceIndex in audio.indices) audio[sourceIndex].toDouble() else 0.0
                // librosa/scipy Hann window with fftbins=True (periodic Hann).
                val hann = 0.5 - 0.5 * cos(2.0 * PI * i / FFT_SIZE)
                real[i] = sample * hann
                imag[i] = 0.0
            }
            fftInPlace(real, imag)
            for (bin in power.indices) power[bin] = real[bin] * real[bin] + imag[bin] * imag[bin]
            for (band in 0 until MEL_BANDS) {
                var sum = 0.0
                val weights = filters[band]
                for (bin in power.indices) sum += weights[bin] * power[bin]
                mel[band][frame] = sum
            }
        }

        var referenceMax = 0.0
        for (band in 0 until MEL_BANDS) for (frame in 0 until FRAME_COUNT) {
            referenceMax = max(referenceMax, mel[band][frame])
        }
        val referenceDb = 10.0 * log10(max(referenceMax, 1e-10))
        val values = DoubleArray(MEL_BANDS * FRAME_COUNT)
        var idx = 0
        var mean = 0.0
        for (band in 0 until MEL_BANDS) for (frame in 0 until FRAME_COUNT) {
            val db = 10.0 * log10(max(mel[band][frame], 1e-10)) - referenceDb
            val clipped = max(db, -80.0) // librosa power_to_db top_db=80
            values[idx++] = clipped
            mean += clipped
        }
        mean /= values.size
        var variance = 0.0
        for (v in values) {
            val d = v - mean
            variance += d * d
        }
        val std = sqrt(variance / values.size)
        val denominator = std + 1e-6
        return FloatArray(values.size) { i -> ((values[i] - mean) / denominator).toFloat() }
    }

    private fun buildMelFilters(): Array<DoubleArray> {
        val minMel = hzToSlaneyMel(20.0)
        val maxMel = hzToSlaneyMel(8_000.0)
        val melPoints = DoubleArray(MEL_BANDS + 2) { i ->
            slaneyMelToHz(minMel + (maxMel - minMel) * i / (MEL_BANDS + 1))
        }
        return Array(MEL_BANDS) { band ->
            val left = melPoints[band]
            val center = melPoints[band + 1]
            val right = melPoints[band + 2]
            val norm = 2.0 / (right - left)
            DoubleArray(FFT_SIZE / 2 + 1) { bin ->
                val hz = bin.toDouble() * SAMPLE_RATE / FFT_SIZE
                val lower = (hz - left) / (center - left)
                val upper = (right - hz) / (right - center)
                max(0.0, min(lower, upper)) * norm
            }
        }
    }

    // Slaney's piecewise linear/log mel conversion (librosa htk=false).
    private fun hzToSlaneyMel(hz: Double): Double {
        val fSp = 200.0 / 3.0
        val minLogHz = 1_000.0
        val minLogMel = minLogHz / fSp
        val logStep = ln(6.4) / 27.0
        return if (hz < minLogHz) hz / fSp else minLogMel + ln(hz / minLogHz) / logStep
    }

    private fun slaneyMelToHz(mel: Double): Double {
        val fSp = 200.0 / 3.0
        val minLogHz = 1_000.0
        val minLogMel = minLogHz / fSp
        val logStep = ln(6.4) / 27.0
        return if (mel < minLogMel) mel * fSp else minLogHz * exp(logStep * (mel - minLogMel))
    }

    private fun fftInPlace(real: DoubleArray, imag: DoubleArray) {
        val n = real.size
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while ((j and bit) != 0) { j = j xor bit; bit = bit shr 1 }
            j = j xor bit
            if (i < j) {
                val tr = real[i]; real[i] = real[j]; real[j] = tr
                val ti = imag[i]; imag[i] = imag[j]; imag[j] = ti
            }
        }
        var len = 2
        while (len <= n) {
            val angle = -2.0 * PI / len
            val wLenR = cos(angle)
            val wLenI = kotlin.math.sin(angle)
            var start = 0
            while (start < n) {
                var wr = 1.0
                var wi = 0.0
                for (k in 0 until len / 2) {
                    val even = start + k
                    val odd = even + len / 2
                    val vr = real[odd] * wr - imag[odd] * wi
                    val vi = real[odd] * wi + imag[odd] * wr
                    real[odd] = real[even] - vr
                    imag[odd] = imag[even] - vi
                    real[even] += vr
                    imag[even] += vi
                    val nextWr = wr * wLenR - wi * wLenI
                    wi = wr * wLenI + wi * wLenR
                    wr = nextWr
                }
                start += len
            }
            len = len shl 1
        }
    }
}
