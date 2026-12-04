import axios from 'axios'

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api'

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000,
  headers: {
    'Content-Type': 'application/json',
  },
})

apiClient.interceptors.request.use(
  (config) => {
    // When sending FormData (file upload), let the browser set multipart/form-data + boundary
    if (typeof FormData !== 'undefined' && config.data instanceof FormData) {
      if (config.headers) {
        delete config.headers['Content-Type']
      }
      return config
    }

    const storedApiKey = localStorage.getItem('scholargraph_gemini_key')
    if (storedApiKey && config.data && typeof config.data === 'object' && !config.data.api_key) {
      config.data = { ...config.data, api_key: storedApiKey }
    }
    return config
  },
  (error) => Promise.reject(error)
)

apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    const message =
      error?.response?.data?.detail ||
      error?.message ||
      'An unexpected network error occurred.'
    return Promise.reject(new Error(message))
  }
)

export async function checkSystemHealth() {
  const { data } = await apiClient.get('/health')
  return data
}

export async function fetchDocuments() {
  const { data } = await apiClient.get('/documents')
  return data
}

export async function deleteDocument(paperId) {
  const { data } = await apiClient.delete(`/documents/${encodeURIComponent(paperId)}`)
  return data
}

export async function deleteAllDocuments() {
  const { data } = await apiClient.delete('/documents')
  return data
}

export async function submitQuery({ query, topK = 5, paperIds = null, apiKey = null, history = [], mode = 'grounded' }) {
  const { data } = await apiClient.post('/query', {
    query,
    top_k: topK,
    paper_ids: paperIds,
    api_key: apiKey,
    history,
    mode,
  })
  return data
}

export function getPaperPdfUrl(paperId) {
  return `${API_BASE_URL}/documents/${encodeURIComponent(paperId)}/pdf`
}

export async function fetchKnowledgeGraph({ entityType = null, minDegree = 1 } = {}) {
  const params = { min_degree: minDegree }
  if (entityType) params.entity_type = entityType
  const { data } = await apiClient.get('/graph', { params })
  return data
}

export async function highlightKnowledgeGraph({
  query = '',
  activeChunkIds = [],
  paperIds = null,
} = {}) {
  const { data } = await apiClient.post('/graph/highlight', {
    query,
    active_chunk_ids: activeChunkIds,
    paper_ids: paperIds,
  })
  return data
}

export async function uploadPdfFiles(files) {
  const fileArray = Array.from(files)
  // Upload files concurrently in per-file requests to avoid monolithic payload size limits,
  // ensure per-document progress updates, and isolate single-file upload failures.
  const taskPromises = fileArray.map(async (file) => {
    try {
      const formData = new FormData()
      formData.append('files', file)
      const { data } = await apiClient.post('/upload', formData)
      return data
    } catch (err) {
      return [
        {
          task_id: `err_${Math.random().toString(36).substring(2, 9)}`,
          filename: file.name,
          status: 'failed',
          progress_percentage: 100,
          error_message: err.message || 'Upload failed',
        },
      ]
    }
  })
  const results = await Promise.all(taskPromises)
  return results.flat()
}

export async function fetchUploadTaskStatus(taskId) {
  const { data } = await apiClient.get(`/upload/${encodeURIComponent(taskId)}`)
  return data
}
