<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { checkHealth, detectImage } from './api/detect'
import type { Detection } from './types/detection'

const fileInput = ref<HTMLInputElement | null>(null)
const previewUrl = ref<string | null>(null)
const annotatedUrl = ref<string | null>(null)
const detections = ref<Detection[]>([])
const loading = ref(false)
const error = ref<string | null>(null)
const health = ref<string>('检查中...')
const dragOver = ref(false)

const classLabels: Record<string, string> = {
  goose_leg: '鹅腿',
  duck_leg: '鸭腿',
}

const summary = computed(() => {
  if (!detections.value.length) return null
  const best = [...detections.value].sort((a, b) => b.confidence - a.confidence)[0]
  const label = classLabels[best.class_name] ?? best.class_name
  return `最可能为：${label}（置信度 ${(best.confidence * 100).toFixed(1)}%）`
})

onMounted(async () => {
  try {
    const res = await checkHealth()
    health.value = `模型已就绪 · ${res.model_path}`
  } catch {
    health.value = '后端未连接，请先启动 FastAPI'
  }
})

function resetPreview() {
  if (previewUrl.value) URL.revokeObjectURL(previewUrl.value)
  previewUrl.value = null
  annotatedUrl.value = null
  detections.value = []
  error.value = null
}

async function handleFile(file: File | undefined) {
  if (!file || !file.type.startsWith('image/')) {
    error.value = '请选择图片文件'
    return
  }

  resetPreview()
  previewUrl.value = URL.createObjectURL(file)
  loading.value = true

  try {
    const result = await detectImage(file)
    detections.value = result.detections
    if (result.annotated_image_base64) {
      annotatedUrl.value = `data:image/jpeg;base64,${result.annotated_image_base64}`
    }
  } catch (e) {
    error.value = e instanceof Error ? e.message : '识别失败'
  } finally {
    loading.value = false
  }
}

function onFileChange(event: Event) {
  const input = event.target as HTMLInputElement
  void handleFile(input.files?.[0])
}

function onDrop(event: DragEvent) {
  dragOver.value = false
  event.preventDefault()
  void handleFile(event.dataTransfer?.files?.[0])
}

function openPicker() {
  fileInput.value?.click()
}

function formatClass(name: string) {
  return classLabels[name] ?? name
}
</script>

<template>
  <div class="page">
    <header class="hero">
      <p class="badge">Ultralytics YOLO26</p>
      <h1>鹅腿鸭腿鉴别器</h1>
      <p class="subtitle">
        上传熟食腿照片，自动检测是鹅腿还是鸭腿。训练你自己的模型后，识别会更准确。
      </p>
      <p class="health">{{ health }}</p>
    </header>

    <main class="layout">
      <section
        class="upload-card"
        :class="{ dragOver, loading }"
        @dragover.prevent="dragOver = true"
        @dragleave.prevent="dragOver = false"
        @drop="onDrop"
        @click="openPicker"
      >
        <input
          ref="fileInput"
          type="file"
          accept="image/*"
          hidden
          @change="onFileChange"
        />
        <div class="upload-inner">
          <span class="upload-icon">📷</span>
          <p v-if="loading">识别中，请稍候…</p>
          <p v-else>点击或拖拽图片到此处</p>
          <small>支持 JPG / PNG / WebP，最大 10MB</small>
        </div>
      </section>

      <section v-if="error" class="alert">{{ error }}</section>

      <section v-if="summary" class="summary">{{ summary }}</section>

      <section v-if="previewUrl || annotatedUrl" class="result-grid">
        <figure v-if="previewUrl">
          <figcaption>原图</figcaption>
          <img :src="previewUrl" alt="原图预览" />
        </figure>
        <figure v-if="annotatedUrl">
          <figcaption>检测结果</figcaption>
          <img :src="annotatedUrl" alt="检测结果" />
        </figure>
      </section>

      <section v-if="detections.length" class="table-card">
        <h2>检测明细</h2>
        <table>
          <thead>
            <tr>
              <th>类别</th>
              <th>置信度</th>
              <th>边界框</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(item, index) in detections" :key="index">
              <td>{{ formatClass(item.class_name) }}</td>
              <td>{{ (item.confidence * 100).toFixed(1) }}%</td>
              <td>
                ({{ item.bbox.x1.toFixed(0) }}, {{ item.bbox.y1.toFixed(0) }}) →
                ({{ item.bbox.x2.toFixed(0) }}, {{ item.bbox.y2.toFixed(0) }})
              </td>
            </tr>
          </tbody>
        </table>
      </section>
    </main>

    <footer class="footer">
      <p>
        默认使用预训练 YOLO26 做演示。请按 README 收集数据、标注并训练
        <code>goose_leg</code> / <code>duck_leg</code> 专用模型。
      </p>
    </footer>
  </div>
</template>
