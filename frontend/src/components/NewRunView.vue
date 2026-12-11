<template>
  <div class="flex h-full flex-col overflow-y-auto px-6 py-8">
    <div class="mx-auto w-full max-w-4xl space-y-5">
      <div class="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 class="text-lg font-semibold tracking-tight text-zinc-900">Новый анализ</h2>
          <p class="text-xs text-zinc-500">
            Загрузите файл (.xlsx, .xls, .csv) и при необходимости опишите бизнес
          </p>
        </div>

        <div class="flex items-center gap-1 rounded-md bg-zinc-200/70 p-1">
          <button
            type="button"
            class="seg-tab"
            :class="{ 'is-active': taskType === 'semantics' }"
            @click="taskType = 'semantics'"
          >
            <Layers class="h-3.5 w-3.5" />
            <span>Семантика и генерация</span>
          </button>
          <button
            type="button"
            class="seg-tab"
            :class="{ 'is-active': taskType === 'audit' }"
            @click="taskType = 'audit'"
          >
            <ShieldAlert class="h-3.5 w-3.5" />
            <span>Аудит объявлений</span>
          </button>
        </div>
      </div>

      <div class="card-surface p-6 space-y-5">
        <div
          class="flex flex-col items-center justify-center gap-3 rounded-md border border-dashed px-6 py-10 text-center transition cursor-pointer"
          :class="isDragging ? 'border-zinc-900 bg-zinc-100' : 'border-zinc-300 bg-zinc-50/70 hover:border-zinc-400'"
          @dragover.prevent="isDragging = true"
          @dragleave.prevent="isDragging = false"
          @drop.prevent="onDrop"
          @click="fileInputRef?.click()"
        >
          <input
            ref="fileInputRef"
            type="file"
            accept=".xlsx,.xls,.csv"
            class="hidden"
            @change="onFilePicked"
          />

          <div class="flex h-11 w-11 items-center justify-center rounded-md border border-zinc-200 bg-white text-zinc-700">
            <FileSpreadsheet class="h-5 w-5" />
          </div>

          <div v-if="selectedFile" class="space-y-1">
            <p class="text-sm font-semibold text-zinc-900">{{ selectedFile.name }}</p>
            <p class="text-xs text-zinc-500">{{ (selectedFile.size / 1024).toFixed(1) }} КБ</p>
          </div>
          <div v-else class="space-y-1">
            <p class="text-sm font-medium text-zinc-800">
              Перетащите файл сюда или нажмите для выбора
            </p>
            <p class="text-xs text-zinc-500">
              {{
                taskType === 'semantics'
                  ? 'Поддерживаются выгрузки поисковых запросов, группировки и списки фраз (.xlsx, .xls, .csv)'
                  : 'Поддерживаются выгрузки объявлений Яндекс.Директа и таблицы объявлений (.xlsx, .xls, .csv)'
              }}
            </p>
          </div>

          <div class="flex items-center gap-2 pt-1" @click.stop>
            <button
              v-if="selectedFile"
              type="button"
              class="btn btn-secondary btn-sm"
              @click="clearFile"
            >
              <X class="h-3.5 w-3.5" />
              <span>Убрать файл</span>
            </button>
            <button
              type="button"
              class="btn btn-secondary btn-sm"
              @click="fileInputRef?.click()"
            >
              <Upload class="h-3.5 w-3.5" />
              <span>Выбрать файл</span>
            </button>
          </div>
        </div>

        <div>
          <label for="biz-ctx-textarea" class="field-label">
            {{
              taskType === 'semantics'
                ? 'Описание бизнеса и ограничений'
                : 'Описание бизнеса, бренды и услуги'
            }}
          </label>
          <textarea
            id="biz-ctx-textarea"
            v-model="businessContext"
            rows="4"
            class="field-textarea resize-y"
            :placeholder="
              taskType === 'semantics'
                ? 'Опишите товары или услуги и ограничения. Явные минус-слова можно указать со знаком минус (например: -бесплатно -бу -авито)'
                : 'Укажите специфику бизнеса, названия брендов, клиник или товаров'
            "
          ></textarea>
        </div>

        <div class="flex flex-wrap items-center justify-between gap-3 border-t border-zinc-200 pt-4">
          <div v-if="taskType === 'semantics'" class="flex flex-wrap items-center gap-4 text-[13px] text-zinc-700">
            <label class="flex items-center gap-1.5" title="Строгость объединения фраз в кластеры (0.50 — крупные группы, 0.90 — узкие)">
              <span class="font-medium text-zinc-600">Порог:</span>
              <input
                v-model.number="threshold"
                type="number"
                min="0.50"
                max="0.95"
                step="0.05"
                :disabled="autoThreshold"
                class="field-input w-20 text-center tabular-nums disabled:cursor-not-allowed disabled:bg-zinc-100 disabled:text-zinc-400"
              />
            </label>

            <label class="flex items-center gap-1.5 cursor-pointer">
              <input v-model="autoThreshold" type="checkbox" class="checkbox-input" />
              <span>Авто-порог</span>
            </label>

            <label class="flex items-center gap-1.5 cursor-pointer" title="Убирать названия городов перед группировкой, чтобы одинаковые услуги из разных городов попадали в один кластер">
              <input v-model="ignoreGeo" type="checkbox" class="checkbox-input" />
              <span>Не делить по городам</span>
            </label>
          </div>

          <div v-else class="flex flex-wrap items-center gap-4 text-[13px] text-zinc-700">
            <label class="flex items-center gap-1.5">
              <span class="font-medium text-zinc-600">Опорная дата:</span>
              <input v-model="referenceDate" type="date" class="field-input w-40" />
            </label>
          </div>

          <button
            type="button"
            :disabled="isSubmitting || !selectedFile"
            class="btn btn-primary btn-lg px-5"
            @click="submitRun"
          >
            <RefreshCw v-if="isSubmitting" class="h-4 w-4 animate-spin" />
            <Play v-else class="h-4 w-4" />
            <span>{{ taskType === 'semantics' ? 'Запустить анализ' : 'Проверить объявления' }}</span>
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'
import {
  Layers,
  ShieldAlert,
  FileSpreadsheet,
  Upload,
  X,
  Play,
  RefreshCw
} from 'lucide-vue-next'
import type { TaskType } from '@/types/chat'

export interface NewRunSubmitPayload {
  taskType: TaskType
  businessContext: string
  ignoreGeo: boolean
  threshold: number
  autoThreshold: boolean
  referenceDate: string
  file: File
}

defineProps<{
  isSubmitting: boolean
}>()

const emit = defineEmits<{
  submit: [NewRunSubmitPayload]
}>()

const taskType = ref<TaskType>('semantics')
const businessContext = ref('')
const selectedFile = ref<File | null>(null)
const fileInputRef = ref<HTMLInputElement | null>(null)
const isDragging = ref(false)

const threshold = ref(0.75)
const autoThreshold = ref(true)
const ignoreGeo = ref(false)
const referenceDate = ref(new Date().toISOString().slice(0, 10))

function onFilePicked(event: Event): void {
  const input = event.target as HTMLInputElement
  selectedFile.value = input.files?.[0] ?? null
}

function onDrop(event: DragEvent): void {
  isDragging.value = false
  const file = event.dataTransfer?.files?.[0] ?? null
  if (file) {
    selectedFile.value = file
  }
}

function clearFile(): void {
  selectedFile.value = null
  if (fileInputRef.value) {
    fileInputRef.value.value = ''
  }
}

function submitRun(): void {
  if (!selectedFile.value) return
  emit('submit', {
    taskType: taskType.value,
    businessContext: businessContext.value,
    ignoreGeo: taskType.value === 'semantics' ? ignoreGeo.value : false,
    threshold: threshold.value,
    autoThreshold: autoThreshold.value,
    referenceDate: referenceDate.value,
    file: selectedFile.value
  })
}
</script>