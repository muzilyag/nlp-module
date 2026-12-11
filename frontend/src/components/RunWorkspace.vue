<template>
  <div v-if="latestPayload" class="flex h-full min-h-0 flex-col bg-[#f7f7f8]">
    <div class="border-b border-zinc-200 bg-white px-6 py-2.5 space-y-2.5">
      <div class="flex flex-wrap items-center justify-between gap-3">
        <div class="flex items-center gap-2 text-xs text-zinc-500">
          <span class="badge badge--neutral">
            {{ latestPayload.kind === 'semantics' ? 'Семантика' : 'Аудит объявлений' }}
          </span>
          <span class="truncate max-w-xs font-medium text-zinc-700">{{ latestPayload.sourceName }}</span>
        </div>

        <div v-if="latestPayload.kind === 'semantics'" class="flex flex-wrap items-center gap-2.5 text-[13px] text-zinc-700">
          <label class="flex items-center gap-1.5" title="Строгость объединения фраз в кластеры (0.50 — крупные группы, 0.90 — узкие)">
            <span class="text-zinc-500">Порог:</span>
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

          <label class="flex items-center gap-1.5 cursor-pointer" title="Убирать названия городов перед кластеризацией">
            <input v-model="ignoreGeo" type="checkbox" class="checkbox-input" />
            <span>Без городов</span>
          </label>

          <button
            type="button"
            :disabled="isRecalculating"
            class="btn btn-primary btn-sm px-3.5"
            @click="triggerRecalc"
          >
            <RefreshCw class="h-3.5 w-3.5" :class="{ 'animate-spin': isRecalculating }" />
            <span>Пересчитать</span>
          </button>
        </div>

        <div v-else class="flex flex-wrap items-center gap-2.5 text-[13px] text-zinc-700">
          <label class="flex items-center gap-1.5">
            <span class="text-zinc-500">Дата проверки:</span>
            <input v-model="referenceDate" type="date" class="field-input w-40" />
          </label>

          <button
            type="button"
            :disabled="isRecalculating"
            class="btn btn-primary btn-sm px-3.5"
            @click="triggerRecalc"
          >
            <RefreshCw class="h-3.5 w-3.5" :class="{ 'animate-spin': isRecalculating }" />
            <span>Перепроверить</span>
          </button>
        </div>
      </div>

      <div class="flex items-start gap-2.5">
        <span class="shrink-0 pt-2 text-xs font-medium text-zinc-500">Описание бизнеса:</span>
        <textarea
          v-model="editBusinessContext"
          rows="2"
          class="field-textarea flex-1 resize-y min-h-[42px] max-h-60 text-xs leading-relaxed"
          :placeholder="
            latestPayload.kind === 'semantics'
              ? 'Опишите бизнес, ограничения и при необходимости минус-слова со знаком минус (-бесплатно -бу). Ctrl + Enter для пересчёта...'
              : 'Укажите бренды, клиники и специфические термины бизнеса (Ctrl + Enter для перепроверки)...'
          "
          @keydown.ctrl.enter.prevent="triggerRecalc"
        ></textarea>
      </div>
    </div>

    <div class="flex min-h-0 flex-1 flex-col gap-4 px-6 py-4">
      <div v-if="latestPayload.kind === 'semantics'" class="grid shrink-0 grid-cols-2 gap-3 lg:grid-cols-4">
        <div class="card-surface px-4 py-3">
          <p class="text-xs font-medium text-zinc-500">Кластеров (порог {{ latestPayload.metrics.threshold }})</p>
          <div class="mt-1 flex items-baseline justify-between">
            <p class="text-xl font-semibold text-zinc-900 tabular-nums">{{ latestPayload.metrics.n_clusters }}</p>
            <span class="text-xs text-zinc-500 tabular-nums">Опт: {{ latestPayload.optimalThreshold }}</span>
          </div>
        </div>

        <div class="card-surface px-4 py-3">
          <p class="text-xs font-medium text-zinc-500">Silhouette Score</p>
          <div class="mt-1 flex items-baseline justify-between">
            <p class="text-xl font-semibold text-zinc-900 tabular-nums">{{ latestPayload.metrics.silhouette ?? '-' }}</p>
            <span class="text-xs text-zinc-500 tabular-nums">DB: {{ latestPayload.metrics.davies_bouldin ?? '-' }}</span>
          </div>
        </div>

        <div class="card-surface px-4 py-3">
          <p class="text-xs font-medium text-zinc-500">Конфликтов и кандидатов</p>
          <div class="mt-1 flex items-baseline justify-between">
            <p
              class="text-xl font-semibold tabular-nums"
              :class="latestPayload.conflicts.length > 0 ? 'text-red-700' : 'text-zinc-900'"
            >
              {{ latestPayload.conflicts.length }}
            </p>
            <span class="text-xs text-zinc-500 tabular-nums">Клонов удалено: {{ latestPayload.removedClonesCount }}</span>
          </div>
        </div>

        <div class="card-surface px-4 py-3">
          <p class="text-xs font-medium text-zinc-500">Черновиков объявлений</p>
          <div class="mt-1 flex items-baseline justify-between">
            <p class="text-xl font-semibold text-zinc-900 tabular-nums">{{ latestPayload.drafts.length }}</p>
            <span class="text-xs text-zinc-500 tabular-nums">Ср. cosine: {{ meanCosine }}</span>
          </div>
        </div>
      </div>

      <div v-else class="grid shrink-0 grid-cols-2 gap-3 lg:grid-cols-4">
        <div class="card-surface px-4 py-3">
          <p class="text-xs font-medium text-zinc-500">Проверено объявлений</p>
          <p class="mt-1 text-xl font-semibold text-zinc-900 tabular-nums">{{ latestPayload.processedCount }}</p>
        </div>

        <div class="card-surface px-4 py-3">
          <p class="text-xs font-medium text-zinc-500">Объявлений с ошибками</p>
          <div class="mt-1 flex items-baseline justify-between">
            <p
              class="text-xl font-semibold tabular-nums"
              :class="latestPayload.adsWithErrors > 0 ? 'text-red-700' : 'text-emerald-700'"
            >
              {{ latestPayload.adsWithErrors }}
            </p>
            <span class="text-xs text-zinc-500 tabular-nums">Замечаний: {{ latestPayload.totalWarnings }}</span>
          </div>
        </div>

        <div class="card-surface px-4 py-3">
          <p class="text-xs font-medium text-zinc-500">Орфография / Гео-конфликты</p>
          <p class="mt-1 text-xl font-semibold text-zinc-900 tabular-nums">
            {{ latestPayload.summaryByType['Орфография'] ?? 0 }} / {{ latestPayload.summaryByType['Несоответствие региона'] ?? 0 }}
          </p>
        </div>

        <div class="card-surface px-4 py-3">
          <p class="text-xs font-medium text-zinc-500">Просроченные акции</p>
          <div class="mt-1 flex items-baseline justify-between">
            <p class="text-xl font-semibold text-zinc-900 tabular-nums">
              {{ latestPayload.summaryByType['Просроченная акция'] ?? 0 }}
            </p>
            <span class="text-xs text-zinc-500 tabular-nums">{{ latestPayload.referenceDate }}</span>
          </div>
        </div>
      </div>

      <div class="card-surface flex min-h-0 flex-1 flex-col overflow-hidden">
        <template v-if="latestPayload.kind === 'semantics'">
          <div class="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-zinc-200 bg-zinc-50 px-4">
            <div class="flex flex-wrap items-center">
              <button
                type="button"
                class="underline-tab"
                :class="{ 'is-active': semTab === 'keywords' }"
                @click="semTab = 'keywords'"
              >
                <span>Ключи и кластеры</span>
                <span class="text-xs text-zinc-400 tabular-nums">{{ latestPayload.keywords.length }}</span>
              </button>
              <button
                type="button"
                class="underline-tab"
                :class="{ 'is-active': semTab === 'conflicts' }"
                @click="semTab = 'conflicts'"
              >
                <span>Конфликты и кандидаты</span>
                <span class="text-xs text-zinc-400 tabular-nums">{{ latestPayload.conflicts.length }}</span>
              </button>
              <button
                type="button"
                class="underline-tab"
                :class="{ 'is-active': semTab === 'drafts' }"
                @click="semTab = 'drafts'"
              >
                <span>Черновики объявлений</span>
                <span class="text-xs text-zinc-400 tabular-nums">{{ latestPayload.drafts.length }}</span>
              </button>
              <button
                type="button"
                class="underline-tab"
                :class="{ 'is-active': semTab === 'charts' }"
                @click="semTab = 'charts'"
              >
                <span>Графики</span>
              </button>
            </div>
          </div>

          <div v-if="semTab === 'keywords'" class="flex min-h-0 flex-1 flex-col">
            <div class="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-zinc-100 px-4 py-2">
              <div class="flex flex-wrap items-center gap-2">
                <select v-model="clusterFilter" class="field-select w-64">
                  <option value="all">Все кластеры ({{ latestPayload.clusters.length }})</option>
                  <option v-for="cl in latestPayload.clusters" :key="cl.clusterId" :value="String(cl.clusterId)">
                    Кластер #{{ cl.clusterId }} ({{ cl.size }} фр.)
                  </option>
                  <option value="minus">Только минус-слова</option>
                </select>

                <div class="relative w-80">
                  <Search class="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-400" />
                  <input
                    v-model="keywordSearch"
                    type="text"
                    placeholder="Поиск по фразе или лемме"
                    class="field-input pl-8"
                  />
                </div>
              </div>

              <button type="button" class="btn btn-secondary btn-sm" @click="exportKeywords(latestPayload)">
                <Download class="h-3.5 w-3.5" />
                <span>Скачать CSV</span>
              </button>
            </div>

            <div class="min-h-0 flex-1 overflow-auto">
              <table class="data-table">
                <thead class="sticky top-0 z-10">
                  <tr>
                    <th class="w-14">ID</th>
                    <th>Исходная фраза</th>
                    <th>Нормализованная лемма</th>
                    <th class="w-28">Кластер</th>
                    <th class="w-56 text-right">Статус</th>
                  </tr>
                </thead>
                <tbody>
                  <tr
                    v-for="kw in visibleKeywords"
                    :key="kw.id"
                    :class="{ 'row-conflict': kw.hasConflict }"
                  >
                    <td class="tabular-nums font-semibold text-zinc-800">{{ kw.id }}</td>
                    <td class="font-medium text-zinc-900">{{ kw.phrase }}</td>
                    <td class="mono-code text-zinc-500">{{ kw.lemma }}</td>
                    <td>
                      <span v-if="kw.clusterId > 0" class="badge badge--neutral">#{{ kw.clusterId }}</span>
                      <span v-else class="text-zinc-400">-</span>
                    </td>
                    <td class="text-right">
                      <span v-if="kw.hasConflict" class="badge badge--err">{{ kw.label }}</span>
                      <span v-else-if="kw.isMinusCandidate" class="badge badge--warn">{{ kw.label }}</span>
                      <span v-else class="badge badge--neutral">{{ kw.label }}</span>
                    </td>
                  </tr>
                </tbody>
              </table>
              <div
                v-if="filteredKeywords.length > visibleKeywords.length"
                class="flex items-center justify-between gap-3 border-t border-zinc-200 bg-zinc-50 px-4 py-2.5 text-xs text-zinc-600"
              >
                <span class="tabular-nums">
                  Показано {{ visibleKeywords.length }} из {{ filteredKeywords.length }}
                </span>
                <div class="flex items-center gap-2">
                  <button
                    type="button"
                    class="btn btn-secondary btn-sm"
                    @click="visibleKeywordLimit += PAGE_SIZE"
                  >
                    Показать ещё {{ Math.min(PAGE_SIZE, filteredKeywords.length - visibleKeywords.length) }}
                  </button>
                  <button
                    type="button"
                    class="btn btn-secondary btn-sm"
                    @click="visibleKeywordLimit = filteredKeywords.length"
                  >
                    Показать все
                  </button>
                </div>
              </div>
            </div>
          </div>

          <div v-else-if="semTab === 'conflicts'" class="flex min-h-0 flex-1 flex-col">
            <div class="flex shrink-0 items-center justify-between gap-2 border-b border-zinc-100 px-4 py-2">
              <select v-model="conflictTypeFilter" class="field-select w-72">
                <option value="all">Все типы ({{ latestPayload.conflicts.length }})</option>
                <option value="Конфликт минус-слова">Блокирующие конфликты</option>
                <option value="Кандидат в минус-слова">Кандидаты (инфомусор)</option>
                <option value="Кандидат в минус-слова (NLI)">Кандидаты по контексту бизнеса</option>
              </select>

              <button
                v-if="latestPayload.conflicts.length > 0"
                type="button"
                class="btn btn-secondary btn-sm"
                @click="exportConflicts(latestPayload)"
              >
                <Download class="h-3.5 w-3.5" />
                <span>Скачать CSV</span>
              </button>
            </div>

            <div class="min-h-0 flex-1 overflow-auto">
              <table class="data-table">
                <thead class="sticky top-0 z-10">
                  <tr>
                    <th class="w-56">Тип</th>
                    <th>Причина (Почему)</th>
                    <th>Рекомендация (Что сделать)</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="c in visibleConflicts" :key="c.id">
                    <td>
                      <span
                        class="badge"
                        :class="c.recType === 'Конфликт минус-слова' ? 'badge--err' : 'badge--warn'"
                      >
                        {{ c.recType }}
                      </span>
                    </td>
                    <td class="text-zinc-700">{{ c.problem }}</td>
                    <td class="font-medium text-zinc-900">{{ c.action }}</td>
                  </tr>
                  <tr v-if="filteredConflicts.length === 0">
                    <td colspan="3" class="py-10 text-center text-sm text-emerald-700">
                      Конфликтов минус-слов и нецелевых кандидатов не найдено.
                    </td>
                  </tr>
                </tbody>
              </table>
              <div
                v-if="filteredConflicts.length > visibleConflicts.length"
                class="flex items-center justify-between gap-3 border-t border-zinc-200 bg-zinc-50 px-4 py-2.5 text-xs text-zinc-600"
              >
                <span class="tabular-nums">
                  Показано {{ visibleConflicts.length }} из {{ filteredConflicts.length }}
                </span>
                <div class="flex items-center gap-2">
                  <button
                    type="button"
                    class="btn btn-secondary btn-sm"
                    @click="visibleConflictLimit += PAGE_SIZE"
                  >
                    Показать ещё {{ Math.min(PAGE_SIZE, filteredConflicts.length - visibleConflicts.length) }}
                  </button>
                  <button
                    type="button"
                    class="btn btn-secondary btn-sm"
                    @click="visibleConflictLimit = filteredConflicts.length"
                  >
                    Показать все
                  </button>
                </div>
              </div>
            </div>
          </div>

          <div v-else-if="semTab === 'drafts'" class="flex min-h-0 flex-1 flex-col">
            <div class="flex shrink-0 justify-end border-b border-zinc-100 px-4 py-2">
              <button
                v-if="latestPayload.drafts.length > 0"
                type="button"
                class="btn btn-secondary btn-sm"
                @click="exportDrafts(latestPayload)"
              >
                <Download class="h-3.5 w-3.5" />
                <span>Скачать CSV</span>
              </button>
            </div>

            <div class="min-h-0 flex-1 overflow-auto">
              <table class="data-table">
                <thead class="sticky top-0 z-10">
                  <tr>
                    <th class="w-24">Кластер</th>
                    <th>Заголовок (≤ 56)</th>
                    <th>Текст объявления (≤ 81)</th>
                    <th class="w-24 text-right">Cosine</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="d in latestPayload.drafts" :key="d.cluster_id">
                    <td class="tabular-nums font-semibold text-zinc-800">#{{ d.cluster_id }} ({{ d.cluster_size }})</td>
                    <td class="font-semibold text-zinc-900">
                      {{ d.title }}
                      <span class="ml-1 text-xs font-normal text-zinc-400">({{ d.title_len }})</span>
                    </td>
                    <td class="text-zinc-700">
                      {{ d.body_text }}
                      <span class="ml-1 text-xs text-zinc-400">({{ d.body_len }})</span>
                    </td>
                    <td class="text-right tabular-nums">
                      <span class="badge badge--ok">{{ d.title_centroid_cosine.toFixed(3) }}</span>
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          <div v-else class="grid min-h-0 flex-1 grid-cols-1 gap-4 overflow-auto p-4 lg:grid-cols-2">
            <div class="flex flex-col rounded-md border border-zinc-200 p-3.5">
              <div class="mb-2.5 flex items-center justify-between gap-2">
                <span class="text-sm font-semibold text-zinc-900">2D-проекция кластеров (PCA)</span>
                <div class="flex items-center gap-1.5">
                  <button
                    type="button"
                    class="btn btn-secondary btn-sm"
                    @click="openZoomModal('pca', '2D-проекция кластеров (PCA)')"
                  >
                    <Maximize2 class="h-3.5 w-3.5" />
                    <span>Масштаб</span>
                  </button>
                  <button
                    type="button"
                    class="btn btn-secondary btn-sm"
                    @click="savePng(pcaCanvasRef, 'plot_clusters_2d.png')"
                  >
                    <Download class="h-3.5 w-3.5" />
                    <span>PNG</span>
                  </button>
                </div>
              </div>
              <div class="min-h-[280px] flex-1">
                <canvas ref="pcaCanvasRef"></canvas>
              </div>
            </div>

            <div class="flex flex-col rounded-md border border-zinc-200 p-3.5">
              <div class="mb-2.5 flex items-center justify-between gap-2">
                <span class="text-sm font-semibold text-zinc-900">Подбор порога clusterThreshold</span>
                <div class="flex items-center gap-1.5">
                  <button
                    type="button"
                    class="btn btn-secondary btn-sm"
                    @click="openZoomModal('sweep', 'Подбор порога clusterThreshold')"
                  >
                    <Maximize2 class="h-3.5 w-3.5" />
                    <span>Масштаб</span>
                  </button>
                  <button
                    type="button"
                    class="btn btn-secondary btn-sm"
                    @click="savePng(sweepCanvasRef, 'plot_threshold_metrics.png')"
                  >
                    <Download class="h-3.5 w-3.5" />
                    <span>PNG</span>
                  </button>
                </div>
              </div>
              <div class="min-h-[280px] flex-1">
                <canvas ref="sweepCanvasRef"></canvas>
              </div>
            </div>
          </div>
        </template>

        <template v-else>
          <div class="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-zinc-200 bg-zinc-50 px-4">
            <div class="flex flex-wrap items-center">
              <button
                type="button"
                class="underline-tab"
                :class="{ 'is-active': auditTab === 'ads' }"
                @click="auditTab = 'ads'"
              >
                <span>Объявления</span>
                <span class="text-xs text-zinc-400 tabular-nums">{{ latestPayload.processedCount }}</span>
              </button>
              <button
                type="button"
                class="underline-tab"
                :class="{ 'is-active': auditTab === 'warnings' }"
                @click="auditTab = 'warnings'"
              >
                <span>Журнал ошибок</span>
                <span class="text-xs text-zinc-400 tabular-nums">{{ latestPayload.totalWarnings }}</span>
              </button>
              <button
                type="button"
                class="underline-tab"
                :class="{ 'is-active': auditTab === 'chart' }"
                @click="auditTab = 'chart'"
              >
                <span>График</span>
              </button>
            </div>
          </div>

          <div v-if="auditTab === 'ads'" class="flex min-h-0 flex-1 flex-col">
            <div class="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-zinc-100 px-4 py-2">
              <div class="flex flex-wrap items-center gap-2">
                <select v-model="auditErrorFilter" class="field-select w-64">
                  <option value="all">Все объявления ({{ latestPayload.ads.length }})</option>
                  <option value="only_errors">Только с ошибками ({{ latestPayload.adsWithErrors }})</option>
                  <option value="Орфография">Орфография</option>
                  <option value="Несоответствие региона">Несоответствие региона</option>
                  <option value="Просроченная акция">Просроченная акция</option>
                </select>

                <div class="relative w-80">
                  <Search class="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-400" />
                  <input
                    v-model="adSearch"
                    type="text"
                    placeholder="Поиск по заголовку или тексту"
                    class="field-input pl-8"
                  />
                </div>
              </div>

              <button type="button" class="btn btn-secondary btn-sm" @click="exportWarnings(latestPayload)">
                <Download class="h-3.5 w-3.5" />
                <span>Скачать CSV</span>
              </button>
            </div>

            <div class="min-h-0 flex-1 overflow-auto">
              <table class="data-table">
                <thead class="sticky top-0 z-10">
                  <tr>
                    <th class="w-14">ID</th>
                    <th class="w-32">Регион</th>
                    <th>Заголовок и текст объявления</th>
                    <th class="w-44 text-right">Статус</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="ad in visibleAuditAds" :key="ad.id">
                    <td class="tabular-nums font-semibold text-zinc-800">{{ ad.id }}</td>
                    <td class="font-medium text-zinc-800">{{ ad.region }}</td>
                    <td>
                      <p>
                        <span class="font-semibold text-zinc-900">{{ ad.title }}.</span>
                        <span class="text-zinc-600"> {{ ad.bodyText }}</span>
                      </p>
                      <ul v-if="ad.warnings.length > 0" class="mt-1.5 space-y-1">
                        <li
                          v-for="w in ad.warnings"
                          :key="w.id"
                          class="text-xs text-red-700"
                        >
                          <span class="font-semibold">[{{ w.warningType }} · {{ w.adElement }}]:</span>
                          {{ w.description }}
                        </li>
                      </ul>
                    </td>
                    <td class="text-right">
                      <span v-if="ad.warnings.length === 0" class="badge badge--ok">Ошибок нет</span>
                      <span v-else class="badge badge--err">Ошибок: {{ ad.warnings.length }}</span>
                    </td>
                  </tr>
                </tbody>
              </table>
              <div
                v-if="filteredAuditAds.length > visibleAuditAds.length"
                class="flex items-center justify-between gap-3 border-t border-zinc-200 bg-zinc-50 px-4 py-2.5 text-xs text-zinc-600"
              >
                <span class="tabular-nums">
                  Показано {{ visibleAuditAds.length }} из {{ filteredAuditAds.length }}
                </span>
                <div class="flex items-center gap-2">
                  <button
                    type="button"
                    class="btn btn-secondary btn-sm"
                    @click="visibleAdLimit += PAGE_SIZE"
                  >
                    Показать ещё {{ Math.min(PAGE_SIZE, filteredAuditAds.length - visibleAuditAds.length) }}
                  </button>
                  <button
                    type="button"
                    class="btn btn-secondary btn-sm"
                    @click="visibleAdLimit = filteredAuditAds.length"
                  >
                    Показать все
                  </button>
                </div>
              </div>
            </div>
          </div>

          <div v-else-if="auditTab === 'warnings'" class="flex min-h-0 flex-1 flex-col">
            <div class="flex shrink-0 justify-end border-b border-zinc-100 px-4 py-2">
              <button
                v-if="latestPayload.warnings.length > 0"
                type="button"
                class="btn btn-secondary btn-sm"
                @click="exportWarnings(latestPayload)"
              >
                <Download class="h-3.5 w-3.5" />
                <span>Скачать CSV</span>
              </button>
            </div>

            <div class="min-h-0 flex-1 overflow-auto">
              <table class="data-table">
                <thead class="sticky top-0 z-10">
                  <tr>
                    <th class="w-20">Объявл.</th>
                    <th class="w-48">Категория</th>
                    <th class="w-36">Элемент</th>
                    <th>Описание</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="w in visibleAuditWarnings" :key="w.id">
                    <td class="tabular-nums font-semibold text-zinc-800">#{{ w.adId }}</td>
                    <td><span class="badge badge--err">{{ w.warningType }}</span></td>
                    <td class="text-zinc-500">{{ w.adElement }}</td>
                    <td class="text-zinc-800">{{ w.description }}</td>
                  </tr>
                  <tr v-if="latestPayload.warnings.length === 0">
                    <td colspan="4" class="py-10 text-center text-sm text-emerald-700">
                      Ошибок в текстах объявлений не найдено.
                    </td>
                  </tr>
                </tbody>
              </table>
              <div
                v-if="latestPayload.warnings.length > visibleAuditWarnings.length"
                class="flex items-center justify-between gap-3 border-t border-zinc-200 bg-zinc-50 px-4 py-2.5 text-xs text-zinc-600"
              >
                <span class="tabular-nums">
                  Показано {{ visibleAuditWarnings.length }} из {{ latestPayload.warnings.length }}
                </span>
                <div class="flex items-center gap-2">
                  <button
                    type="button"
                    class="btn btn-secondary btn-sm"
                    @click="visibleWarningLimit += PAGE_SIZE"
                  >
                    Показать ещё {{ Math.min(PAGE_SIZE, latestPayload.warnings.length - visibleAuditWarnings.length) }}
                  </button>
                  <button
                    type="button"
                    class="btn btn-secondary btn-sm"
                    @click="visibleWarningLimit = latestPayload.warnings.length"
                  >
                    Показать все
                  </button>
                </div>
              </div>
            </div>
          </div>

          <div v-else class="flex min-h-0 flex-1 flex-col p-4">
            <div class="flex min-h-0 flex-1 flex-col rounded-md border border-zinc-200 p-3.5">
              <div class="mb-2.5 flex items-center justify-between gap-2">
                <span class="text-sm font-semibold text-zinc-900">Распределение ошибок аудита по типам</span>
                <div class="flex items-center gap-1.5">
                  <button
                    v-if="latestPayload.totalWarnings > 0"
                    type="button"
                    class="btn btn-secondary btn-sm"
                    @click="openZoomModal('audit', 'Распределение ошибок аудита по типам')"
                  >
                    <Maximize2 class="h-3.5 w-3.5" />
                    <span>Масштаб</span>
                  </button>
                  <button
                    type="button"
                    class="btn btn-secondary btn-sm"
                    @click="savePng(auditCanvasRef, 'plot_audit_summary.png')"
                  >
                    <Download class="h-3.5 w-3.5" />
                    <span>PNG</span>
                  </button>
                </div>
              </div>
              <div v-if="latestPayload.totalWarnings > 0" class="min-h-[280px] flex-1">
                <canvas ref="auditCanvasRef"></canvas>
              </div>
              <p v-else class="py-12 text-center text-sm text-emerald-700">
                Ошибок нет - график пуст.
              </p>
            </div>
          </div>
        </template>
      </div>
    </div>

    <div v-if="zoomModalKind" class="modal-backdrop" @click.self="closeZoomModal">
      <div role="dialog" aria-modal="true" class="modal-panel max-w-6xl">
        <div class="modal-header">
          <h3 class="section-title">{{ zoomModalTitle }}</h3>
          <div class="flex items-center gap-1.5">
            <button
              type="button"
              :disabled="zoomPercent <= 100"
              class="btn btn-secondary btn-sm"
              @click="changeZoom(-25)"
            >
              <ZoomOut class="h-3.5 w-3.5" />
            </button>
            <span class="w-14 text-center text-xs font-semibold tabular-nums text-zinc-700">
              {{ zoomPercent }}%
            </span>
            <button
              type="button"
              :disabled="zoomPercent >= 300"
              class="btn btn-secondary btn-sm"
              @click="changeZoom(25)"
            >
              <ZoomIn class="h-3.5 w-3.5" />
            </button>
            <button type="button" class="btn btn-secondary btn-sm" @click="zoomPercent = 100">
              <RotateCcw class="h-3.5 w-3.5" />
              <span>Сброс</span>
            </button>
            <button
              type="button"
              class="btn btn-secondary btn-sm"
              @click="savePng(zoomCanvasRef, `${zoomModalKind}_zoom.png`)"
            >
              <Download class="h-3.5 w-3.5" />
              <span>PNG</span>
            </button>
            <button type="button" aria-label="Закрыть" class="btn-icon" @click="closeZoomModal">
              <X class="h-4 w-4" />
            </button>
          </div>
        </div>
        <div class="h-[72vh] overflow-auto bg-white p-5">
          <div
            :style="{
              width: `${zoomPercent}%`,
              height: `${zoomPercent}%`,
              minWidth: '100%',
              minHeight: '100%'
            }"
          >
            <canvas ref="zoomCanvasRef"></canvas>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, watch, nextTick, onBeforeUnmount } from 'vue'
import Chart, { type Plugin } from 'chart.js/auto'
import {
  Download,
  Maximize2,
  ZoomIn,
  ZoomOut,
  RotateCcw,
  X,
  RefreshCw,
  Search
} from 'lucide-vue-next'
import { downloadCsv } from '@/services/api'
import type {
  AuditPayload,
  ChatSessionDetail,
  MessagePayload,
  SemanticsPayload,
  TaskType
} from '@/types/chat'

export interface RecalculateParams {
  taskType: TaskType
  businessContext: string
  ignoreGeo: boolean
  threshold: number
  autoThreshold: boolean
  referenceDate: string
}

type ChartKind = 'pca' | 'sweep' | 'audit'

const props = defineProps<{
  session: ChatSessionDetail
  isRecalculating: boolean
}>()

const emit = defineEmits<{
  recalculate: [RecalculateParams]
}>()

const semTab = ref<'keywords' | 'conflicts' | 'drafts' | 'charts'>('keywords')
const auditTab = ref<'ads' | 'warnings' | 'chart'>('ads')

const clusterFilter = ref('all')
const keywordSearch = ref('')
const conflictTypeFilter = ref('all')
const auditErrorFilter = ref('all')
const adSearch = ref('')

const PAGE_SIZE = 200
const visibleKeywordLimit = ref(PAGE_SIZE)
const visibleConflictLimit = ref(PAGE_SIZE)
const visibleAdLimit = ref(PAGE_SIZE)
const visibleWarningLimit = ref(PAGE_SIZE)

const threshold = ref(0.75)
const autoThreshold = ref(false)
const ignoreGeo = ref(false)
const editBusinessContext = ref('')
const referenceDate = ref(new Date().toISOString().slice(0, 10))

const pcaCanvasRef = ref<HTMLCanvasElement | null>(null)
const sweepCanvasRef = ref<HTMLCanvasElement | null>(null)
const auditCanvasRef = ref<HTMLCanvasElement | null>(null)
const activeCharts: Chart[] = []

const zoomModalKind = ref<ChartKind | null>(null)
const zoomModalTitle = ref('')
const zoomPercent = ref(100)
const zoomCanvasRef = ref<HTMLCanvasElement | null>(null)
let zoomChart: Chart | null = null

const PALETTE = [
  '#18181b', '#2563eb', '#059669', '#ea580c', '#7c3aed',
  '#0891b2', '#ca8a04', '#db2777', '#4f46e5', '#0d9488'
]

const whiteBgPlugin: Plugin = {
  id: 'whiteBg',
  beforeDraw(chart) {
    const { ctx, width, height } = chart
    ctx.save()
    ctx.globalCompositeOperation = 'destination-over'
    ctx.fillStyle = '#ffffff'
    ctx.fillRect(0, 0, width, height)
    ctx.restore()
  }
}

const latestPayload = computed<MessagePayload | null>(() => {
  for (let i = props.session.messages.length - 1; i >= 0; i--) {
    const p = props.session.messages[i].payload
    if (p) return p
  }
  return null
})

watch(
  () => props.session,
  (sess) => {
    editBusinessContext.value = sess.businessContext || ''
    ignoreGeo.value = Boolean(sess.ignoreGeo)
    autoThreshold.value = false
    clusterFilter.value = 'all'
    keywordSearch.value = ''
    visibleKeywordLimit.value = PAGE_SIZE
    visibleConflictLimit.value = PAGE_SIZE
    visibleAdLimit.value = PAGE_SIZE
    visibleWarningLimit.value = PAGE_SIZE
    conflictTypeFilter.value = 'all'
    auditErrorFilter.value = 'all'
    adSearch.value = ''

    const p = latestPayload.value
    if (p?.kind === 'semantics') {
      threshold.value = p.metrics.threshold
    } else if (p?.kind === 'audit') {
      referenceDate.value = p.referenceDate
    }
  },
  { immediate: true }
)

const meanCosine = computed(() => {
  const p = latestPayload.value
  if (!p || p.kind !== 'semantics' || p.drafts.length === 0) return '-'
  const total = p.drafts.reduce((acc, d) => acc + d.title_centroid_cosine, 0)
  return (total / p.drafts.length).toFixed(3)
})

const filteredKeywords = computed(() => {
  const p = latestPayload.value
  if (!p || p.kind !== 'semantics') return []
  const q = keywordSearch.value.trim().toLowerCase()
  return p.keywords.filter((k) => {
    const byCluster =
      clusterFilter.value === 'all'
        ? true
        : clusterFilter.value === 'minus'
          ? k.isMinus
          : k.clusterId === Number(clusterFilter.value)
    const byText = !q || k.phrase.toLowerCase().includes(q) || k.lemma.toLowerCase().includes(q)
    return byCluster && byText
  })
})

const visibleKeywords = computed(() =>
  filteredKeywords.value.slice(0, visibleKeywordLimit.value)
)

watch([clusterFilter, keywordSearch], () => {
  visibleKeywordLimit.value = PAGE_SIZE
})

const filteredConflicts = computed(() => {
  const p = latestPayload.value
  if (!p || p.kind !== 'semantics') return []
  if (conflictTypeFilter.value === 'all') return p.conflicts
  return p.conflicts.filter((c) => c.recType === conflictTypeFilter.value)
})

const visibleConflicts = computed(() =>
  filteredConflicts.value.slice(0, visibleConflictLimit.value)
)

const filteredAuditAds = computed(() => {
  const p = latestPayload.value
  if (!p || p.kind !== 'audit') return []
  const q = adSearch.value.trim().toLowerCase()
  return p.ads.filter((ad) => {
    const byErr =
      auditErrorFilter.value === 'all'
        ? true
        : auditErrorFilter.value === 'only_errors'
          ? ad.warnings.length > 0
          : ad.warnings.some((w) => w.warningType === auditErrorFilter.value)
    const byText =
      !q ||
      ad.title.toLowerCase().includes(q) ||
      ad.bodyText.toLowerCase().includes(q) ||
      ad.region.toLowerCase().includes(q)
    return byErr && byText
  })
})

const visibleAuditAds = computed(() =>
  filteredAuditAds.value.slice(0, visibleAdLimit.value)
)

const visibleAuditWarnings = computed(() => {
  const p = latestPayload.value
  if (!p || p.kind !== 'audit') return []
  return p.warnings.slice(0, visibleWarningLimit.value)
})

watch(conflictTypeFilter, () => {
  visibleConflictLimit.value = PAGE_SIZE
})

watch([auditErrorFilter, adSearch], () => {
  visibleAdLimit.value = PAGE_SIZE
})

function triggerRecalc(): void {
  const p = latestPayload.value
  if (!p) return
  emit('recalculate', {
    taskType: p.kind,
    businessContext: editBusinessContext.value,
    ignoreGeo: p.kind === 'semantics' ? ignoreGeo.value : false,
    threshold: threshold.value,
    autoThreshold: autoThreshold.value,
    referenceDate: referenceDate.value
  })
}

function buildPcaChart(canvas: HTMLCanvasElement, data: SemanticsPayload): Chart {
  const byCluster = new Map<number, typeof data.pcaPoints>()
  for (const pt of data.pcaPoints) {
    const arr = byCluster.get(pt.clusterId) ?? []
    arr.push(pt)
    byCluster.set(pt.clusterId, arr)
  }
  const sorted = [...byCluster.entries()].sort((a, b) => b[1].length - a[1].length).slice(0, 10)
  const phraseLookup = sorted.map(([, pts]) => pts.map((p) => p.phrase))

  return new Chart(canvas, {
    type: 'scatter',
    data: {
      datasets: sorted.map(([cid, pts], idx) => ({
        label: `#${cid} (${pts.length})`,
        data: pts.map((p) => ({ x: p.x, y: p.y })),
        backgroundColor: PALETTE[idx % PALETTE.length],
        pointRadius: pts.map((p) => (p.isCentroid ? 7.5 : 5)),
        pointStyle: pts.map((p) => (p.isMinusCandidate ? 'crossRot' : p.isCentroid ? 'star' : 'circle'))
      }))
    },
    plugins: [whiteBgPlugin],
    options: {
      responsive: true,
      maintainAspectRatio: false,
      devicePixelRatio: 3,
      plugins: {
        legend: { position: 'right', labels: { boxWidth: 11, font: { size: 11 } } },
        tooltip: {
          callbacks: {
            label(ctx) {
              const phrase = phraseLookup[ctx.datasetIndex]?.[ctx.dataIndex] ?? ''
              return `${ctx.dataset.label}: ${phrase}`
            }
          }
        }
      },
      scales: {
        x: { title: { display: true, text: `PC1 (${data.pcaVariance[0]}%)` } },
        y: { title: { display: true, text: `PC2 (${data.pcaVariance[1]}%)` } }
      }
    }
  })
}

function buildSweepChart(canvas: HTMLCanvasElement, data: SemanticsPayload): Chart {
  return new Chart(canvas, {
    type: 'line',
    data: {
      labels: data.thresholdSweep.map((s) => s.threshold.toFixed(2)),
      datasets: [
        {
          label: 'Silhouette',
          data: data.thresholdSweep.map((s) => s.silhouette),
          borderColor: '#18181b',
          backgroundColor: '#18181b',
          tension: 0.2,
          yAxisID: 'y'
        },
        {
          label: 'Кластеров',
          data: data.thresholdSweep.map((s) => s.n_clusters),
          borderColor: '#ea580c',
          backgroundColor: '#ea580c',
          borderDash: [5, 5],
          tension: 0.2,
          yAxisID: 'y1'
        }
      ]
    },
    plugins: [whiteBgPlugin],
    options: {
      responsive: true,
      maintainAspectRatio: false,
      devicePixelRatio: 3,
      scales: {
        y: { type: 'linear', position: 'left', title: { display: true, text: 'Silhouette' } },
        y1: { type: 'linear', position: 'right', grid: { drawOnChartArea: false }, title: { display: true, text: 'Кластеров' } }
      }
    }
  })
}

function buildAuditChart(canvas: HTMLCanvasElement, data: AuditPayload): Chart {
  return new Chart(canvas, {
    type: 'bar',
    data: {
      labels: Object.keys(data.summaryByType),
      datasets: [
        {
          label: 'Количество',
          data: Object.values(data.summaryByType),
          backgroundColor: ['#dc2626', '#7c3aed', '#f59e0b']
        }
      ]
    },
    plugins: [whiteBgPlugin],
    options: {
      responsive: true,
      maintainAspectRatio: false,
      devicePixelRatio: 3,
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true, ticks: { precision: 0 } } }
    }
  })
}

function destroyCharts(): void {
  while (activeCharts.length > 0) {
    activeCharts.pop()?.destroy()
  }
}

function destroyZoomChart(): void {
  zoomChart?.destroy()
  zoomChart = null
}

async function renderVisibleCharts(): Promise<void> {
  destroyCharts()
  const p = latestPayload.value
  if (!p) return
  if (p.kind === 'semantics' && semTab.value === 'charts') {
    await nextTick()
    if (pcaCanvasRef.value && p.pcaPoints.length > 0) {
      activeCharts.push(buildPcaChart(pcaCanvasRef.value, p))
    }
    if (sweepCanvasRef.value && p.thresholdSweep.length > 0) {
      activeCharts.push(buildSweepChart(sweepCanvasRef.value, p))
    }
  } else if (p.kind === 'audit' && auditTab.value === 'chart' && p.totalWarnings > 0) {
    await nextTick()
    if (auditCanvasRef.value) {
      activeCharts.push(buildAuditChart(auditCanvasRef.value, p))
    }
  }
}

watch([semTab, auditTab, latestPayload], renderVisibleCharts)

async function openZoomModal(kind: ChartKind, title: string): Promise<void> {
  zoomModalKind.value = kind
  zoomModalTitle.value = title
  zoomPercent.value = 100
  await nextTick()
  destroyZoomChart()
  const p = latestPayload.value
  if (!zoomCanvasRef.value || !p) return
  if (kind === 'pca' && p.kind === 'semantics') {
    zoomChart = buildPcaChart(zoomCanvasRef.value, p)
  } else if (kind === 'sweep' && p.kind === 'semantics') {
    zoomChart = buildSweepChart(zoomCanvasRef.value, p)
  } else if (kind === 'audit' && p.kind === 'audit') {
    zoomChart = buildAuditChart(zoomCanvasRef.value, p)
  }
}

function closeZoomModal(): void {
  destroyZoomChart()
  zoomModalKind.value = null
}

function changeZoom(delta: number): void {
  zoomPercent.value = Math.max(100, Math.min(300, zoomPercent.value + delta))
}

function savePng(canvas: HTMLCanvasElement | null, filename: string): void {
  if (!canvas) return
  const link = document.createElement('a')
  link.href = canvas.toDataURL('image/png', 1.0)
  link.download = filename
  link.click()
}

function exportKeywords(data: SemanticsPayload): void {
  downloadCsv(
    'clustered_keywords.csv',
    ['ID', 'Фраза', 'Лемма', 'Кластер', 'Минус', 'Статус'],
    data.keywords.map((k) => [k.id, k.phrase, k.lemma, k.clusterId, k.isMinus ? 1 : 0, k.label])
  )
}

function exportConflicts(data: SemanticsPayload): void {
  downloadCsv(
    'minus_conflicts.csv',
    ['ID', 'Тип', 'Почему', 'Что сделать'],
    data.conflicts.map((c) => [c.id, c.recType, c.problem, c.action])
  )
}

function exportDrafts(data: SemanticsPayload): void {
  downloadCsv(
    'generated_ads.csv',
    ['Кластер', 'Центроид', 'Заголовок', 'Текст', 'Cosine', 'Режим'],
    data.drafts.map((d) => [d.cluster_id, d.centroid_phrase, d.title, d.body_text, d.title_centroid_cosine, d.mode_used])
  )
}

function exportWarnings(data: AuditPayload): void {
  downloadCsv(
    'audit_warnings.csv',
    ['ID', 'Объявление', 'Тип', 'Элемент', 'Описание'],
    data.warnings.map((w) => [w.id, w.adId, w.warningType, w.adElement, w.description])
  )
}

onBeforeUnmount(() => {
  destroyCharts()
  destroyZoomChart()
})
</script>