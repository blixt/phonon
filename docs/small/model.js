import { load } from "./phonon.js";
// Static hosting may serve .gz with or without Content-Encoding. Decode once.
export async function openModel(id, signal) {
  const response = await fetch(
    new URL("./models/" + id + ".gz", import.meta.url),
    { signal },
  );
  if (!response.ok) throw Error("Missing model " + id);
  const stream =
    response.headers.get("Content-Encoding") === "gzip"
      ? response.body
      : response.body.pipeThrough(new DecompressionStream("gzip"));
  return load(new Response(stream));
}
