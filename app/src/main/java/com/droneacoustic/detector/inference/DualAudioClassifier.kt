package com.droneacoustic.detector.inference

import android.content.Context
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONObject
import java.io.Closeable
import java.nio.FloatBuffer

data class ModelPrediction(
    val modelName: String,
    val ready: Boolean,
    val label: String,
    val score: Float,
    val candidates: List<Pair<String, Float>> = emptyList(),
    val error: String? = null
)

/** Loads and runs the desktop project's two detector checkpoints as ONNX models. */
class DualAudioClassifier(context: Context) : Closeable {
    private val environment = OrtEnvironment.getEnvironment()
    private val primary: LoadedModel
    private val secondary: LoadedModel

    private data class LoadedModel(
        val name: String,
        val session: OrtSession?,
        val labels: List<String>,
        val inputName: String,
        val error: String?
    )

    init {
        val labels = runCatching {
            val json = context.assets.open("model_labels.json").bufferedReader().use { it.readText() }
            JSONObject(json)
        }.getOrNull()
        primary = loadModel(context, "AI 1 · Primary", "audio_model.onnx", labels?.optJSONArray("ai1"))
        secondary = loadModel(context, "AI 2 · Second opinion", "audio_model_copy.onnx", labels?.optJSONArray("ai2"))
    }

    val status: String
        get() = when {
            primary.session != null && secondary.session != null -> "Both detector models loaded"
            primary.session != null -> "AI 1 loaded · AI 2 unavailable: ${secondary.error}"
            secondary.session != null -> "AI 2 loaded · AI 1 unavailable: ${primary.error}"
            else -> "Models not ready: ${primary.error ?: secondary.error ?: "export ONNX models first"}"
        }

    fun classify(twoSecondPcm: FloatArray): List<ModelPrediction> {
        if (primary.session == null && secondary.session == null) {
            return listOf(runModel(primary, FloatArray(0)), runModel(secondary, FloatArray(0)))
        }
        val mel = LibrosaMelPreprocessor.compute(twoSecondPcm)
        return listOf(runModel(primary, mel), runModel(secondary, mel))
    }

    private fun loadModel(
        context: Context,
        name: String,
        assetName: String,
        labelsArray: org.json.JSONArray?
    ): LoadedModel {
        return try {
            require(labelsArray != null) { "model_labels.json missing or invalid" }
            val labels = List(labelsArray.length()) { labelsArray.getString(it) }
            require(labels.isNotEmpty()) { "No category labels found for $name" }
            val bytes = context.assets.open(assetName).use { it.readBytes() }
            val options = OrtSession.SessionOptions()
            val session = try { environment.createSession(bytes, options) } finally { options.close() }
            LoadedModel(name, session, labels, session.inputNames.first(), null)
        } catch (e: Exception) {
            LoadedModel(name, null, emptyList(), "", e.message ?: e.javaClass.simpleName)
        }
    }

    private fun runModel(model: LoadedModel, mel: FloatArray): ModelPrediction {
        val session = model.session ?: return ModelPrediction(
            model.name, false, "NOT LOADED", 0f, error = model.error
        )
        return try {
            val shape = longArrayOf(1, 1, LibrosaMelPreprocessor.MEL_BANDS.toLong(), LibrosaMelPreprocessor.FRAME_COUNT.toLong())
            OnnxTensor.createTensor(environment, FloatBuffer.wrap(mel), shape).use { tensor ->
                session.run(mapOf(model.inputName to tensor)).use { result ->
                    val raw = result[0].value as Array<*>
                    val logits = raw[0] as FloatArray
                    require(logits.size == model.labels.size) {
                        "${model.name} returned ${logits.size} scores for ${model.labels.size} labels"
                    }
                    val probabilities = softmax(logits)
                    val ordered = probabilities.indices
                        .map { it to probabilities[it] }
                        .sortedByDescending { it.second }
                    val candidates = ordered.take(minOf(5, ordered.size)).map { (index, score) ->
                        (model.labels.getOrElse(index) { "class_$index" }) to score
                    }
                    val best = candidates.firstOrNull()
                    ModelPrediction(
                        model.name, true, best?.first ?: "unknown", best?.second ?: 0f, candidates
                    )
                }
            }
        } catch (e: Exception) {
            ModelPrediction(model.name, false, "INFERENCE ERROR", 0f, error = e.message ?: e.javaClass.simpleName)
        }
    }

    private fun softmax(logits: FloatArray): FloatArray {
        if (logits.isEmpty()) return FloatArray(0)
        val maxValue = logits.maxOrNull() ?: 0f
        val exps = FloatArray(logits.size) { kotlin.math.exp((logits[it] - maxValue).toDouble()).toFloat() }
        val sum = exps.sum().coerceAtLeast(1e-20f)
        return FloatArray(exps.size) { exps[it] / sum }
    }

    override fun close() {
        runCatching { primary.session?.close() }
        runCatching { secondary.session?.close() }
    }
}
