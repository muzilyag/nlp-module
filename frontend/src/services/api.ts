import type {
  AuthResponse,
  AuthUser,
  ChatSessionDetail,
  ChatSessionSummary,
  TaskType
} from '@/types/chat'

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000/api/v1'
const TOKEN_KEY = 'nlp_chat_token'

let unauthorizedHandler: (() => void) | null = null

export function getStoredToken(): string | null {
  return localStorage.getItem(TOKEN_KEY)
}

export function setStoredToken(token: string | null): void {
  if (token) {
    localStorage.setItem(TOKEN_KEY, token)
  } else {
    localStorage.removeItem(TOKEN_KEY)
  }
}

export function onUnauthorized(handler: () => void): void {
  unauthorizedHandler = handler
}

interface FastApiValidationItem {
  type?: string
  loc?: Array<string | number>
  msg?: string
  ctx?: {
    min_length?: number
  }
}

function formatApiError(detail: unknown, status: number): string {
  if (typeof detail === 'string' && detail.trim()) {
    return detail
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const first = detail[0] as FastApiValidationItem
    const field = String(first.loc?.[first.loc.length - 1] ?? '')

    if (field === 'password') {
      const min = first.ctx?.min_length ?? 4
      return first.type === 'string_too_short'
        ? `Пароль слишком короткий (минимум ${min} симв.)`
        : 'Некорректный пароль'
    }
    if (field === 'login') {
      if (first.type === 'string_pattern_mismatch') {
        return 'Логин: от 3 до 32 символов (латиница, цифры, _ . -)'
      }
      const min = first.ctx?.min_length ?? 2
      return `Логин слишком короткий (минимум ${min} симв.)`
    }
    if (field === 'title') {
      return 'Название должно содержать от 1 до 160 символов'
    }
    if (first.msg) {
      return first.msg
    }
  }
  return `HTTP ${status}`
}

async function request<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers)
  if (!headers.has('Content-Type') && !(options.body instanceof FormData)) {
    headers.set('Content-Type', 'application/json')
  }
  const token = getStoredToken()
  if (token) {
    headers.set('Authorization', `Bearer ${token}`)
  }

  const res = await fetch(`${API_BASE}${endpoint}`, { ...options, headers })

  if (res.status === 401) {
    setStoredToken(null)
    if (unauthorizedHandler) {
      unauthorizedHandler()
    }
    throw new Error('Требуется авторизация')
  }

  if (!res.ok) {
    const err = (await res.json().catch(() => ({ detail: 'Ошибка сервера' }))) as { detail?: unknown }
    throw new Error(formatApiError(err.detail, res.status))
  }
  return res.json() as Promise<T>
}

export const chatApi = {
  async login(login: string, password: string): Promise<AuthResponse> {
    const res = await request<AuthResponse>('/auth/login', {
      method: 'POST',
      body: JSON.stringify({ login, password })
    })
    if (res.ok) {
      setStoredToken(res.token)
    }
    return res
  },

  async register(login: string, password: string): Promise<AuthResponse> {
    const res = await request<AuthResponse>('/auth/register', {
      method: 'POST',
      body: JSON.stringify({ login, password })
    })
    if (res.ok) {
      setStoredToken(res.token)
    }
    return res
  },

  me(): Promise<{ ok: true; user: AuthUser }> {
    return request<{ ok: true; user: AuthUser }>('/auth/me', { method: 'GET' })
  },

  listSessions(): Promise<ChatSessionSummary[]> {
    return request<ChatSessionSummary[]>('/chat/sessions', { method: 'GET' })
  },

  createSession(): Promise<ChatSessionDetail> {
    return request<ChatSessionDetail>('/chat/sessions', { method: 'POST' })
  },

  getSession(sessionId: number): Promise<ChatSessionDetail> {
    return request<ChatSessionDetail>(`/chat/sessions/${sessionId}`, { method: 'GET' })
  },

  renameSession(sessionId: number, title: string): Promise<ChatSessionSummary> {
    return request<ChatSessionSummary>(`/chat/sessions/${sessionId}`, {
      method: 'PATCH',
      body: JSON.stringify({ title })
    })
  },

  deleteSession(sessionId: number): Promise<{ ok: boolean }> {
    return request<{ ok: boolean }>(`/chat/sessions/${sessionId}`, { method: 'DELETE' })
  },

  sendMessage(params: {
    sessionId: number
    taskType: TaskType
    businessContext?: string
    ignoreGeo?: boolean
    threshold: number
    autoThreshold: boolean
    maxRows: number
    referenceDate?: string
    file?: File | null
  }): Promise<ChatSessionDetail> {
    const form = new FormData()
    form.append('taskType', params.taskType)
    if (params.businessContext !== undefined) {
      form.append('businessContext', params.businessContext)
    }
    if (params.ignoreGeo !== undefined) {
      form.append('ignoreGeo', String(params.ignoreGeo))
    }
    form.append('threshold', String(params.threshold))
    form.append('autoThreshold', String(params.autoThreshold))
    form.append('maxRows', String(params.maxRows))
    if (params.referenceDate) {
      form.append('referenceDate', params.referenceDate)
    }
    if (params.file) {
      form.append('file', params.file)
    }
    return request<ChatSessionDetail>(`/chat/sessions/${params.sessionId}/messages`, {
      method: 'POST',
      body: form
    })
  }
}

export function downloadCsv(filename: string, headers: string[], rows: Array<Array<string | number>>): void {
  const escape = (v: string | number): string => `"${String(v).replace(/"/g, '""')}"`
  const csv = [headers.map(escape).join(';'), ...rows.map((r) => r.map(escape).join(';'))].join('\r\n')
  const blob = new Blob(['\uFEFF' + csv], { type: 'text/csv;charset=utf-8;' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  URL.revokeObjectURL(url)
}