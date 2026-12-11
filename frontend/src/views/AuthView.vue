<template>
  <div class="auth-page">
    <div class="auth-card">
      <div class="flex items-center gap-3">
        <div class="brand-mark">
          <Cpu class="h-4 w-4" />
        </div>
        <div>
          <p class="text-[15px] font-semibold tracking-tight text-zinc-900">NlpSemantics</p>
          <p class="text-xs text-zinc-500">Интеллектуальная обработка и генерация текстов</p>
        </div>
      </div>

      <div class="mt-5 grid grid-cols-2 gap-1 rounded-md bg-zinc-100 p-1">
        <button
          type="button"
          class="seg-tab justify-center"
          :class="{ 'is-active': authMode === 'login' }"
          @click="switchMode('login')"
        >
          <LogIn class="h-3.5 w-3.5" />
          <span>Вход</span>
        </button>
        <button
          type="button"
          class="seg-tab justify-center"
          :class="{ 'is-active': authMode === 'register' }"
          @click="switchMode('register')"
        >
          <UserPlus class="h-3.5 w-3.5" />
          <span>Регистрация</span>
        </button>
      </div>

      <form class="mt-4 space-y-3.5" @submit.prevent="handleSubmit">
        <div>
          <label for="login-input" class="field-label">Логин</label>
          <input
            id="login-input"
            v-model="login"
            type="text"
            required
            autocomplete="username"
            placeholder="Введите логин"
            class="field-input field-input-lg"
            :class="{ 'field-input--error': Boolean(errorMessage) }"
            @input="errorMessage = ''"
          />
        </div>

        <div>
          <label for="password-input" class="field-label">Пароль</label>
          <div class="relative">
            <input
              id="password-input"
              v-model="password"
              :type="showPassword ? 'text' : 'password'"
              required
              autocomplete="current-password"
              placeholder="Введите пароль"
              class="field-input field-input-lg pr-10"
              :class="{ 'field-input--error': Boolean(errorMessage) }"
              @input="errorMessage = ''"
            />
            <button
              type="button"
              :aria-label="showPassword ? 'Скрыть пароль' : 'Показать пароль'"
              class="btn-icon absolute right-1.5 top-1/2 -translate-y-1/2"
              @click="showPassword = !showPassword"
            >
              <EyeOff v-if="showPassword" class="h-4 w-4" />
              <Eye v-else class="h-4 w-4" />
            </button>
          </div>
        </div>

        <div v-if="errorMessage" role="alert" class="alert-box alert-box--err">
          <AlertCircle class="mt-0.5 h-4 w-4 shrink-0" />
          <span>{{ errorMessage }}</span>
        </div>

        <button type="submit" :disabled="isSubmitting" class="btn btn-primary btn-lg w-full">
          <RefreshCw v-if="isSubmitting" class="h-4 w-4 animate-spin" />
          <span>{{ authMode === 'login' ? 'Войти' : 'Зарегистрироваться' }}</span>
        </button>
      </form>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref } from 'vue'
import { Cpu, Eye, EyeOff, AlertCircle, RefreshCw, LogIn, UserPlus } from 'lucide-vue-next'
import { chatApi } from '@/services/api'
import type { AuthUser } from '@/types/chat'

const emit = defineEmits<{
  authenticated: [AuthUser]
}>()

const authMode = ref<'login' | 'register'>('login')
const login = ref('')
const password = ref('')
const showPassword = ref(false)
const isSubmitting = ref(false)
const errorMessage = ref('')

function switchMode(mode: 'login' | 'register'): void {
  authMode.value = mode
  errorMessage.value = ''
  login.value = ''
  password.value = ''
}

async function handleSubmit(): Promise<void> {
  errorMessage.value = ''
  isSubmitting.value = true
  try {
    const res =
      authMode.value === 'login'
        ? await chatApi.login(login.value, password.value)
        : await chatApi.register(login.value, password.value)
    if (!res.ok) {
      errorMessage.value = res.error
      return
    }
    emit('authenticated', res.user)
  } catch (err) {
    errorMessage.value = err instanceof Error ? err.message : 'Нет соединения с сервером'
  } finally {
    isSubmitting.value = false
  }
}
</script>