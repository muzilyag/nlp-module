<template>
  <div class="app-shell">
    <div v-if="isCheckingSession" class="auth-page">
      <p class="text-sm text-zinc-500">Загрузка...</p>
    </div>

    <AuthView v-else-if="!currentUser" @authenticated="onAuthenticated" />

    <div v-else class="flex h-screen overflow-hidden bg-[#f7f7f8]">
      <aside
        v-show="sidebarOpen"
        :style="{ width: `${sidebarWidth}px` }"
        class="relative flex shrink-0 flex-col border-r border-zinc-200 bg-[#f4f4f5]"
      >
        <div class="flex h-[54px] items-center justify-between gap-2 border-b border-zinc-200 px-4">
          <div class="flex min-w-0 items-center gap-2.5">
            <div class="brand-mark">
              <Cpu class="h-4 w-4" />
            </div>
            <span class="truncate text-[15px] font-semibold tracking-tight text-zinc-900">
              NlpSemantics
            </span>
          </div>

          <button
            type="button"
            title="Свернуть боковую панель"
            aria-label="Свернуть боковую панель"
            class="btn-icon hover:bg-zinc-200/70"
            @click="sidebarOpen = false"
          >
            <PanelLeftClose class="h-4 w-4" />
          </button>
        </div>

        <div class="p-3">
          <button type="button" class="btn btn-primary w-full" @click="startNewRun">
            <Plus class="h-4 w-4" />
            <span>Новый анализ</span>
          </button>
        </div>

        <div class="flex-1 overflow-y-auto px-2.5 pb-3">
          <p class="sidebar-section-label mt-1">История запусков</p>
          <div v-if="sessions.length === 0" class="px-2.5 py-4 text-[13.5px] leading-relaxed text-zinc-400">
            Запусков пока нет. Загрузите файл справа.
          </div>
          <div v-else class="space-y-1">
            <div
              v-for="sess in sessions"
              :key="sess.id"
              class="group relative flex items-center justify-between gap-1.5 rounded-md border px-3 py-2 text-[13.5px] transition cursor-pointer"
              :class="
                activeSession?.id === sess.id
                  ? 'border-zinc-300 bg-white text-zinc-900 shadow-sm'
                  : 'border-transparent text-zinc-600 hover:bg-zinc-200/60 hover:text-zinc-900'
              "
              @click="selectSession(sess.id)"
            >
              <span
                v-if="activeSession?.id === sess.id"
                class="absolute inset-y-1.5 left-0 w-[3px] rounded-r bg-zinc-900"
              ></span>

              <div v-if="renamingSessionId === sess.id" class="flex min-w-0 flex-1 items-center gap-1" @click.stop>
                <input
                  v-model="renameDraft"
                  type="text"
                  maxlength="160"
                  class="h-7 flex-1 rounded border border-zinc-900 bg-white px-2 text-xs text-zinc-900 focus:outline-none"
                  @keyup.enter="confirmRename(sess.id)"
                  @keyup.esc="cancelRename"
                />
                <button
                  type="button"
                  aria-label="Сохранить название"
                  class="rounded p-1 text-emerald-700 hover:bg-emerald-50"
                  @click="confirmRename(sess.id)"
                >
                  <Check class="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  aria-label="Отмена"
                  class="rounded p-1 text-zinc-400 hover:bg-zinc-100"
                  @click="cancelRename"
                >
                  <X class="h-3.5 w-3.5" />
                </button>
              </div>

              <template v-else>
                <div class="min-w-0 flex-1">
                  <div class="flex items-center gap-1.5">
                    <span class="shrink-0 rounded bg-zinc-200/80 px-1.5 py-0.5 text-[10.5px] font-semibold text-zinc-700">
                      {{ sess.taskType === 'semantics' ? 'Сем' : 'Ауд' }}
                    </span>
                    <p class="truncate font-medium">{{ sess.title }}</p>
                  </div>
                  <p class="mt-0.5 text-xs text-zinc-400 tabular-nums">
                    {{ formatDate(sess.updatedAt) }}
                    <span v-if="sess.summaryBadge"> · {{ sess.summaryBadge }}</span>
                  </p>
                </div>

                <div class="flex shrink-0 items-center gap-0.5 opacity-0 transition group-hover:opacity-100">
                  <button
                    type="button"
                    title="Переименовать"
                    aria-label="Переименовать запуск"
                    class="rounded p-1 text-zinc-400 hover:bg-zinc-100 hover:text-zinc-800"
                    @click.stop="beginRename(sess)"
                  >
                    <Pencil class="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    title="Удалить"
                    aria-label="Удалить запуск"
                    class="rounded p-1 text-zinc-400 hover:bg-red-50 hover:text-red-600"
                    @click.stop="removeSession(sess.id)"
                  >
                    <Trash2 class="h-3.5 w-3.5" />
                  </button>
                </div>
              </template>
            </div>
          </div>
        </div>

        <div class="border-t border-zinc-200 px-4 py-3">
          <div class="flex items-center justify-between gap-2">
            <p class="truncate mono-code text-xs font-semibold text-zinc-800">
              {{ currentUser.login }}
            </p>
            <button type="button" title="Выйти" aria-label="Выйти" class="btn btn-secondary btn-sm" @click="logout">
              <LogOut class="h-4 w-4" />
            </button>
          </div>
        </div>

        <div
          title="Потяните для изменения ширины панели"
          class="absolute inset-y-0 right-0 w-1 cursor-col-resize hover:bg-zinc-400/60"
          @mousedown.prevent="startSidebarResize"
        ></div>
      </aside>

      <div class="flex min-w-0 flex-1 flex-col">
        <header class="topbar flex items-center justify-between gap-3">
          <div class="flex min-w-0 items-center gap-2.5">
            <button
              v-if="!sidebarOpen"
              type="button"
              title="Показать боковую панель"
              aria-label="Показать боковую панель"
              class="btn btn-secondary btn-sm px-2.5"
              @click="sidebarOpen = true"
            >
              <PanelLeftOpen class="h-4 w-4" />
            </button>

            <button
              v-if="!sidebarOpen"
              type="button"
              class="btn btn-primary btn-sm"
              @click="startNewRun"
            >
              <Plus class="h-3.5 w-3.5" />
              <span>Новый анализ</span>
            </button>

            <h1 class="truncate text-[15px] font-semibold text-zinc-900">
              {{ activeSession?.title || 'Новый анализ' }}
            </h1>
            <button
              v-if="activeSession"
              type="button"
              title="Переименовать запуск"
              aria-label="Переименовать текущий запуск"
              class="btn-icon"
              @click="beginRename(activeSession)"
            >
              <Pencil class="h-3.5 w-3.5" />
            </button>
          </div>
        </header>

        <main class="min-h-0 flex-1">
          <RunWorkspace
            v-if="activeSession"
            :session="activeSession"
            :is-recalculating="isProcessing"
            @recalculate="handleRecalculate"
          />

          <NewRunView
            v-else
            :is-submitting="isProcessing"
            @submit="handleCreateRun"
          />
        </main>
      </div>
    </div>

    <div class="fixed bottom-5 right-5 z-50 flex max-w-sm flex-col gap-2">
      <div
        v-for="toast in toasts"
        :key="toast.id"
        class="toast-item"
        :class="`toast-item--${toast.kind}`"
      >
        <p class="text-[13px] font-medium text-zinc-800">{{ toast.message }}</p>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount } from 'vue'
import {
  Cpu,
  Plus,
  Trash2,
  Pencil,
  Check,
  X,
  LogOut,
  PanelLeftClose,
  PanelLeftOpen
} from 'lucide-vue-next'
import { chatApi, getStoredToken, onUnauthorized, setStoredToken } from '@/services/api'
import AuthView from '@/views/AuthView.vue'
import NewRunView, { type NewRunSubmitPayload } from '@/components/NewRunView.vue'
import RunWorkspace, { type RecalculateParams } from '@/components/RunWorkspace.vue'
import type {
  AuthUser,
  ChatSessionDetail,
  ChatSessionSummary,
  ToastKind
} from '@/types/chat'

interface ToastMessage {
  id: number
  message: string
  kind: ToastKind
}

const isCheckingSession = ref(true)
const sidebarOpen = ref(true)
const sidebarWidth = ref(284)
const currentUser = ref<AuthUser | null>(null)
const sessions = ref<ChatSessionSummary[]>([])
const activeSession = ref<ChatSessionDetail | null>(null)
const toasts = ref<ToastMessage[]>([])
const isProcessing = ref(false)

const renamingSessionId = ref<number | null>(null)
const renameDraft = ref('')

function pushToast(message: string, kind: ToastKind = 'info'): void {
  const id = Date.now() + Math.random()
  toasts.value.push({ id, message, kind })
  setTimeout(() => {
    toasts.value = toasts.value.filter((t) => t.id !== id)
  }, 3600)
}

function formatDate(iso: string): string {
  const dt = new Date(iso)
  return dt.toLocaleString('ru-RU', { day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit' })
}

let isResizingSidebar = false

function onSidebarMouseMove(event: MouseEvent): void {
  if (!isResizingSidebar) return
  sidebarWidth.value = Math.max(230, Math.min(420, event.clientX))
}

function stopSidebarResize(): void {
  isResizingSidebar = false
  window.removeEventListener('mousemove', onSidebarMouseMove)
  window.removeEventListener('mouseup', stopSidebarResize)
}

function startSidebarResize(): void {
  isResizingSidebar = true
  window.addEventListener('mousemove', onSidebarMouseMove)
  window.addEventListener('mouseup', stopSidebarResize)
}

async function loadWorkspace(): Promise<void> {
  const list = await chatApi.listSessions()
  sessions.value = list
  if (list.length > 0) {
    activeSession.value = await chatApi.getSession(list[0].id)
  } else {
    activeSession.value = null
  }
}

async function onAuthenticated(user: AuthUser): Promise<void> {
  currentUser.value = user
  try {
    await loadWorkspace()
  } catch {
    pushToast('Не удалось загрузить историю запусков', 'error')
  }
}

function logout(): void {
  setStoredToken(null)
  currentUser.value = null
  sessions.value = []
  activeSession.value = null
}

function startNewRun(): void {
  cancelRename()
  activeSession.value = null
}

function beginRename(sess: ChatSessionSummary): void {
  sidebarOpen.value = true
  renamingSessionId.value = sess.id
  renameDraft.value = sess.title
}

function cancelRename(): void {
  renamingSessionId.value = null
  renameDraft.value = ''
}

async function confirmRename(sessionId: number): Promise<void> {
  const title = renameDraft.value.trim()
  if (!title) {
    cancelRename()
    return
  }
  try {
    const updated = await chatApi.renameSession(sessionId, title)
    const idx = sessions.value.findIndex((s) => s.id === sessionId)
    if (idx !== -1) {
      sessions.value[idx] = updated
    }
    if (activeSession.value?.id === sessionId) {
      activeSession.value = { ...activeSession.value, title: updated.title }
    }
    cancelRename()
  } catch (err) {
    pushToast(err instanceof Error ? err.message : 'Ошибка переименования', 'error')
  }
}

async function selectSession(sessionId: number): Promise<void> {
  cancelRename()
  try {
    activeSession.value = await chatApi.getSession(sessionId)
  } catch (err) {
    pushToast(err instanceof Error ? err.message : 'Ошибка загрузки запуска', 'error')
  }
}

async function removeSession(sessionId: number): Promise<void> {
  try {
    await chatApi.deleteSession(sessionId)
    sessions.value = sessions.value.filter((s) => s.id !== sessionId)
    if (activeSession.value?.id === sessionId) {
      activeSession.value = sessions.value.length > 0 ? await chatApi.getSession(sessions.value[0].id) : null
    }
  } catch (err) {
    pushToast(err instanceof Error ? err.message : 'Ошибка удаления', 'error')
  }
}

async function handleCreateRun(payload: NewRunSubmitPayload): Promise<void> {
  if (isProcessing.value) return
  isProcessing.value = true
  let createdId: number | null = null
  try {
    const created = await chatApi.createSession()
    createdId = created.id
    const updated = await chatApi.sendMessage({
      sessionId: created.id,
      taskType: payload.taskType,
      businessContext: payload.businessContext,
      ignoreGeo: payload.ignoreGeo,
      threshold: payload.threshold,
      autoThreshold: payload.autoThreshold,
      maxRows: 0,
      referenceDate: payload.taskType === 'audit' ? payload.referenceDate : undefined,
      file: payload.file
    })
    activeSession.value = updated
    sessions.value = await chatApi.listSessions()
    pushToast('Анализ завершён', 'success')
  } catch (err) {
    if (createdId !== null) {
      await chatApi.deleteSession(createdId).catch(() => {})
    }
    pushToast(err instanceof Error ? err.message : 'Ошибка обработки данных', 'error')
  } finally {
    isProcessing.value = false
  }
}

async function handleRecalculate(params: RecalculateParams): Promise<void> {
  if (!activeSession.value || isProcessing.value) return
  isProcessing.value = true
  try {
    const updated = await chatApi.sendMessage({
      sessionId: activeSession.value.id,
      taskType: params.taskType,
      businessContext: params.businessContext,
      ignoreGeo: params.ignoreGeo,
      threshold: params.threshold,
      autoThreshold: params.autoThreshold,
      maxRows: 0,
      referenceDate: params.taskType === 'audit' ? params.referenceDate : undefined
    })
    activeSession.value = updated
    sessions.value = await chatApi.listSessions()
    pushToast('Данные пересчитаны', 'success')
  } catch (err) {
    pushToast(err instanceof Error ? err.message : 'Ошибка пересчёта', 'error')
  } finally {
    isProcessing.value = false
  }
}

onMounted(async () => {
  onUnauthorized(() => {
    currentUser.value = null
    activeSession.value = null
    sessions.value = []
  })

  if (getStoredToken()) {
    try {
      const res = await chatApi.me()
      currentUser.value = res.user
      await loadWorkspace()
    } catch {
      setStoredToken(null)
    }
  }
  isCheckingSession.value = false
})

onBeforeUnmount(stopSidebarResize)
</script>