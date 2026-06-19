export interface BoundingBox {
  x1: number
  y1: number
  x2: number
  y2: number
}

export interface Detection {
  class_id: number
  class_name: string
  confidence: number
  bbox: BoundingBox
}

export interface DetectResponse {
  image_width: number
  image_height: number
  detections: Detection[]
  annotated_image_base64: string | null
}

export interface HealthResponse {
  status: string
  model_path: string
  model_loaded: boolean
}
