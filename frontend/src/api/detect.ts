import type { DetectResponse, HealthResponse } from '../types/detection'

export async function checkHealth(): Promise<HealthResponse> {
  const res = await fetch('/api/health')
  if (!res.ok) throw new Error('后端服务不可用')
  return res.json()
}

export async function detectImage(file: File): Promise<DetectResponse> {
  const form = new FormData()
  form.append('file', file)

  const res = await fetch('/api/detect', {
    method: 'POST',
    body: form,
  })

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: '识别失败' }))
    throw new Error(err.detail ?? '识别失败')
  }

  return res.json()
}
