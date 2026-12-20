// Pages cannot set isolation headers. Enable threads only on this demo's
// CPU route and its worker assets. Private browsing may allow just one thread.
export async function enableThreads(cpu) {
  const sw = navigator.serviceWorker;
  if (!sw || crossOriginIsolated || navigator.hardwareConcurrency < 2)
    return false;
  if (
    !cpu &&
    (await navigator.gpu
      ?.requestAdapter({ powerPreference: "high-performance" })
      .catch(() => null))
  )
    return false;
  const key = location.pathname + "-isolation";
  const url = new URL(location.href);
  if (url.searchParams.has("cpu") && sessionStorage.getItem(key)) return false;
  await Promise.all(
    ["./?cpu", "./cpu/"].map(async (scope) => {
      const r = await sw.register("./coi.js", { scope });
      const w = r.installing ?? r.waiting ?? r.active;
      if (w && w.state !== "activated")
        await new Promise((resolve, reject) => {
          setTimeout(reject, 5000);
          w.addEventListener("statechange", () => {
            if (w.state === "activated") resolve();
            if (w.state === "redundant") reject();
          });
        });
    }),
  );
  sessionStorage.setItem(key, "1");
  location.replace(cpu ? "./?cpu=force" : "./?cpu");
  return true;
}
