async function request(path, params = {}) {
  const url = new URL(path, window.location.origin);
  applyParams(url, params);

  const response = await fetch(url);
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.error || `Request failed: ${response.status}`);
  }
  return response.json();
}

function applyParams(url, params = {}) {
  Object.entries(params).forEach(([key, value]) => {
    if (value !== "" && value !== null && value !== undefined) {
      url.searchParams.set(key, value);
    }
  });
}

export function fetchOverview(filters) {
  return request("/api/analysis/overview", filters);
}

export function fetchMessages(filters) {
  return request("/api/messages", filters);
}

export function fetchTopQuestions(filters) {
  return request("/api/analysis/questions/top", filters);
}

export function fetchSentiment(filters) {
  return request("/api/analysis/sentiment", filters);
}

export function fetchTimeline(filters) {
  return request("/api/messages/timeline", filters);
}

export function fetchClusters(filters) {
  return request("/api/analysis/clusters", filters);
}

export function fetchLocalModels() {
  return request("/api/models");
}

export function fetchTagConfig() {
  return request("/api/config/tags");
}

export async function updateTagConfig(payload) {
  const response = await fetch("/api/config/tags", {
    method: "PUT",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify(payload)
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.error || `Request failed: ${response.status}`);
  }
  return response.json();
}

export async function downloadModel(payload) {
  const response = await fetch("/api/models/download", {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify(payload)
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.error || `Request failed: ${response.status}`);
  }
  return response.json();
}

export function openRealtimeAnalysisStream(filters, handlers) {
  const url = new URL("/api/analysis/stream", window.location.origin);
  applyParams(url, filters);
  const source = new EventSource(url);

  source.addEventListener("analysis", (event) => {
    const data = JSON.parse(event.data);
    handlers.onAnalysis?.(data);
  });
  source.addEventListener("error", (event) => {
    handlers.onError?.(event);
  });
  source.onerror = (event) => {
    handlers.onError?.(event);
  };

  return source;
}
