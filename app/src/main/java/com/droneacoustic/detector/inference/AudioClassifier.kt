package com.droneacoustic.detector.inference

import com.droneacoustic.detector.domain.ClassPrediction

/**
 * Inference boundary for the desktop model port.
 * A concrete implementation must not be enabled until the original trained checkpoint
 * and exact label order are available and parity-tested against Python.
 */
interface AudioClassifier {
    val labels: List<String>
    suspend fun classify(windowPcmFloat: FloatArray): List<ClassPrediction>
}
