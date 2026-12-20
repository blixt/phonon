/** A cached response, if there is one. */
export declare function lookup(key: string): Promise<Response | undefined>;
/** Keeps `body` under `key` when the cache has room. */
export declare function store(key: string, body: BodyInit): Promise<void>;
/** Start saving a download while the GPU initializes. The caller waits for
 *  stored before transferring the buffer to a worker or finishing the load. */
export declare function fetchCached(url: string, progress?: (percent: number) => void): Promise<{
    buffer: ArrayBuffer;
    stored: Promise<void>;
}>;
export declare function cached(url: string): Promise<ArrayBuffer>;
