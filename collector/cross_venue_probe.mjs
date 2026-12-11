// Node.js 22+. Run alongside the production collector with a separate output file.
import { closeSync, openSync, writeSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { setTimeout as sleep } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';

const aerodromePool = '0x42609aa1e58c5dd7e5a012dc74118fff975f0eac';
const uniswapPool = '0xfbb6eed8e7aa03b138556eedaf5d271a5e1e43ef';
const swap = '0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67';
const topic = 'orderbook.1.BTCUSDT';
const stamp = () => Math.floor((performance.timeOrigin + performance.now()) * 1_000);

function quote(bid, ask, id, bidQty, askQty, exchangeMs = null) {
    const [bid_px, ask_px, bid_qty, ask_qty] = [bid, ask, bidQty, askQty].map(Number);
    if (![bid_px, ask_px, bid_qty, ask_qty].every(x => Number.isFinite(x) && x > 0) || bid_px >= ask_px) {
        throw new Error('Invalid top-of-book quote');
    }
    return { kind: 'quote', id, bid_px, ask_px, bid_qty, ask_qty,
        ts_exchange: exchangeMs === null ? null : exchangeMs * 1_000 };
}

export function decodeSwap(log, pool = aerodromePool) {
    if (log.address.toLowerCase() !== pool || log.topics[0] !== swap ||
        !/^0x[0-9a-f]{320}$/i.test(log.data)) {
        throw new Error('Unexpected Base Swap log');
    }
    const word = i => BigInt('0x' + log.data.slice(2 + 64 * i, 66 + 64 * i));
    const usdcRaw = BigInt.asIntN(256, word(0));
    const btcRaw = BigInt.asIntN(256, word(1));
    const sqrtPrice = Number(word(2)) / 2 ** 96;
    // token0 is USDC (6 decimals), token1 is cbBTC (8 decimals).
    return {
        kind: log.removed ? 'swap_removed' : 'swap',
        id: log.blockHash + ':' + log.logIndex,
        block: Number(log.blockNumber),
        tx: log.transactionHash,
        ts_exchange: log.blockTimestampMs ? Number(log.blockTimestampMs) * 1_000
            : log.blockTimestamp ? Number(log.blockTimestamp) * 1_000_000 : null,
        side: btcRaw < 0n ? 'buy' : 'sell',
        btc: Math.abs(Number(btcRaw)) / 1e8,
        usdc: Math.abs(Number(usdcRaw)) / 1e6,
        pool_price: 100 / sqrtPrice ** 2,
    };
}

function connect(feed, write, signal, connection) {
    return new Promise(resolve => {
        const ws = new WebSocket(feed.url);
        let last = performance.now();
        let subscription;
        const row = (data, ts = stamp()) => write({
            venue: feed.name, connection, ts_local: ts, ...data,
        });
        const stop = () => ws.close();
        const timer = setInterval(() => {
            if (performance.now() - last > 45_000) {
                row({ kind: 'stale_connection' });
                stop();
            } else if (feed.name === 'bybit' && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ op: 'ping' }));
            } else if (feed.name === 'okx' && ws.readyState === WebSocket.OPEN) {
                ws.send('ping');
            } else if (feed.pool && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'eth_blockNumber', params: [] }));
            }
        }, 15_000);
        signal.addEventListener('abort', stop, { once: true });
        ws.addEventListener('open', () => {
            row({ kind: 'open' });
            if (feed.subscribe) ws.send(JSON.stringify(feed.subscribe));
        });
        ws.addEventListener('message', event => {
            const ts = stamp();
            last = performance.now();
            try {
                if (event.data === 'pong') return;
                const message = JSON.parse(event.data);
                if (message.error || message.success === false || message.event === 'error') {
                    row({ kind: 'subscription_error', detail: message.error ?? message.ret_msg ?? message.msg }, ts);
                    stop();
                } else if (feed.name === 'bybit' && message.topic === topic) {
                    const { s, a, b, u } = message.data;
                    if (s !== 'BTCUSDT' || message.type !== 'snapshot') throw new Error('Unexpected Bybit topic payload');
                    row(quote(b[0][0], a[0][0], u, b[0][1], a[0][1], message.cts ?? message.ts), ts);
                } else if (feed.name === 'binance' && message.s === 'BTCUSDT') {
                    row(quote(message.b, message.a, message.u, message.B, message.A), ts);
                } else if (feed.name === 'okx' && message.arg?.channel === 'bbo-tbt' &&
                           message.arg.instId === 'BTC-USDT' && message.data) {
                    for (const { asks, bids, ts: exchangeTs, seqId } of message.data) {
                        row(quote(bids[0][0], asks[0][0], seqId, bids[0][1], asks[0][1], exchangeTs), ts);
                    }
                } else if (feed.pool && message.id === 1 && message.result) {
                    subscription = message.result;
                    row({ kind: 'subscribed' }, ts);
                } else if (subscription && message.method === 'eth_subscription' &&
                           message.params.subscription === subscription) {
                    row(decodeSwap(message.params.result, feed.pool), ts);
                } else if ((message.op === 'subscribe' && message.success === true) ||
                           (feed.name === 'okx' && message.event === 'subscribe')) {
                    row({ kind: 'subscribed' }, ts);
                }
            } catch (error) {
                row({ kind: 'parse_error', detail: error.message }, ts);
            }
        });
        ws.addEventListener('error', event => {
            row({ kind: 'socket_error', detail: event.message || String(event.error ?? '') });
            stop();
        });
        ws.addEventListener('close', event => {
            clearInterval(timer);
            signal.removeEventListener('abort', stop);
            row({ kind: 'close', code: event.code, reason: event.reason });
            resolve();
        }, { once: true });
    });
}

export async function main() {
    const { values } = parseArgs({ options: {
        out: { type: 'string' },
        seconds: { type: 'string', default: '60' },
        binance: { type: 'boolean', default: false },
        expanded: { type: 'boolean', default: false },
    } });
    const seconds = Number(values.seconds);
    if (!values.out || !Number.isFinite(seconds) || seconds <= 0) {
        throw new Error('Usage: node cross_venue_probe.mjs --out probe.ndjson --seconds 60 [--binance] [--expanded]');
    }
    const baseFeed = (name, pool) => ({
        name, pool, url: 'wss://base-rpc.publicnode.com',
        subscribe: { jsonrpc: '2.0', id: 1, method: 'eth_subscribe',
            params: ['logs', { address: pool, topics: [swap] }] },
    });
    const feeds = [
        { name: 'bybit', url: 'wss://stream.bybit.com/v5/public/spot',
            subscribe: { op: 'subscribe', args: [topic] } },
        baseFeed('aerodrome', aerodromePool),
    ];
    if (values.expanded) feeds.push(
        { name: 'okx', url: 'wss://ws.okx.com/ws/v5/public',
            subscribe: { op: 'subscribe', args: [{ channel: 'bbo-tbt', instId: 'BTC-USDT' }] } },
        baseFeed('uniswap', uniswapPool),
    );
    if (values.binance) feeds.push({ name: 'binance', url: 'wss://stream.binance.com:9443/ws/btcusdt@bookTicker' });
    const file = openSync(values.out, 'wx');
    const controller = new AbortController();
    const stop = () => controller.abort();
    const timer = setTimeout(stop, seconds * 1000);
    process.once('SIGINT', stop);
    process.once('SIGTERM', stop);
    const write = row => writeSync(file, JSON.stringify(row) + '\n');
    try {
        await Promise.all(feeds.map(async feed => {
            for (let connection = 1; !controller.signal.aborted; connection++) {
                await connect(feed, write, controller.signal, connection);
                if (!controller.signal.aborted) {
                    await sleep(2_000, undefined, { signal: controller.signal }).catch(error => {
                        if (error.name !== 'AbortError') throw error;
                    });
                }
            }
        }));
    } finally {
        clearTimeout(timer);
        process.removeListener('SIGINT', stop);
        process.removeListener('SIGTERM', stop);
        closeSync(file);
    }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    await main();
}
