export type TaskType = 'semantics' | 'audit'
export type ToastKind = 'success' | 'error' | 'info'

export interface AuthUser {
  id: number
  login: string
  fullName: string
  role: string
  roleLabel: string
}

export type AuthResponse =
  | { ok: true; token: string; user: AuthUser }
  | { ok: false; error: string }

export interface KeywordRow {
  id: number
  adgroupId: number
  phrase: string
  lemma: string
  clusterId: number
  isMinus: boolean
  isMinusCandidate: boolean
  hasConflict: boolean
  label: string
}

export interface ClusterSummary {
  clusterId: number
  centroidPhrase: string
  size: number
  meanCohesion: number
}

export interface ConflictRecommendation {
  id: number
  adgroupId: number
  recType: string
  problem: string
  action: string
}

export interface AdDraft {
  cluster_id: number
  cluster_size: number
  centroid_phrase: string
  title: string
  title_len: number
  body_text: string
  body_len: number
  title_centroid_cosine: number
  mode_used: string
}

export interface ClusterMetrics {
  threshold: number
  n_clusters: number
  silhouette: number | null
  davies_bouldin: number | null
  calinski_harabasz: number | null
}

export interface ThresholdSweepPoint {
  threshold: number
  n_clusters: number
  silhouette: number | null
  davies_bouldin: number | null
  calinski_harabasz: number | null
}

export interface PcaPoint {
  id: number
  phrase: string
  clusterId: number
  x: number
  y: number
  isCentroid: boolean
  isMinusCandidate: boolean
}

export interface SemanticsPayload {
  kind: 'semantics'
  sourceName: string
  modelName: string
  metrics: ClusterMetrics
  optimalThreshold: number
  removedClonesCount: number
  thresholdSweep: ThresholdSweepPoint[]
  clusters: ClusterSummary[]
  keywords: KeywordRow[]
  conflicts: ConflictRecommendation[]
  conflictsByType: Record<string, number>
  drafts: AdDraft[]
  pcaPoints: PcaPoint[]
  pcaVariance: [number, number]
}

export interface AdWarning {
  id: number
  adId: number
  warningType: string
  adElement: string
  description: string
}

export interface AuditedAd {
  id: number
  group: string
  region: string
  title: string
  bodyText: string
  promoEndDate: string | null
  warnings: AdWarning[]
}

export interface AuditPayload {
  kind: 'audit'
  sourceName: string
  referenceDate: string
  processedCount: number
  adsWithErrors: number
  totalWarnings: number
  summaryByType: Record<string, number>
  ads: AuditedAd[]
  warnings: AdWarning[]
}

export type MessagePayload = SemanticsPayload | AuditPayload

export interface ChatMessage {
  id: number
  role: 'user' | 'assistant'
  taskType: TaskType
  content: string
  attachmentName: string | null
  payload: MessagePayload | null
  createdAt: string
}

export interface ChatSessionSummary {
  id: number
  title: string
  taskType: TaskType
  summaryBadge: string
  messageCount: number
  keywordsInContext: number
  adsInContext: number
  createdAt: string
  updatedAt: string
}

export interface ChatSessionDetail extends ChatSessionSummary {
  businessContext: string
  ignoreGeo: boolean
  messages: ChatMessage[]
}