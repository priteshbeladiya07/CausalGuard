// Queue an engine run and follow it until it finishes.
import { api } from "./api.js";

const POLL_START = 250;
const POLL_MAX = 1200;

/**
 * @param {{kind: string, config: object, title?: string}} request
 * @param {{onProgress?: (job) => void, signal?: {cancelled: boolean, jobId?: string}}} options
 * @returns {Promise<object>} the finished job (status "succeeded")
 */
export async function runJob(request, { onProgress = () => {}, control = {} } = {}) {
  const queued = await api.post("/api/runs", request);
  let job = queued.job;
  control.jobId = job.id;
  onProgress(job);
  let delay = POLL_START;
  while (job.status === "queued" || job.status === "running") {
    await new Promise((resolve) => setTimeout(resolve, delay));
    delay = Math.min(POLL_MAX, Math.round(delay * 1.25));
    job = (await api.get(`/api/jobs/${job.id}`)).job;
    onProgress(job);
  }
  if (job.status === "succeeded") return job;
  const error = new Error(job.status === "cancelled" ? "The run was cancelled." : (job.error || "The run failed."));
  error.cancelled = job.status === "cancelled";
  throw error;
}

export function cancelJob(jobId) {
  return api.post(`/api/jobs/${jobId}/cancel`);
}
