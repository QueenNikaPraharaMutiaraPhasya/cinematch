// Run after npm run build. Chrome uses a fresh profile and a local synthetic API.
import { createServer } from 'node:http'
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { mkdtempSync, readFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import assert from 'node:assert/strict'

async function exercise() {
  const frame = document.querySelector('iframe')
  const key = 'cinematch.exclusions.v1'
  const wait = () => new Promise(resolve => setTimeout(resolve, 80))
  const check = (ok, message) => { if (!ok) throw Error(message) }
  const find = selector => frame.contentDocument.querySelector(selector)
  const text = () => frame.contentDocument.body.innerText
  const calls = []
  const pending = []
  async function load() {
    await new Promise(resolve => {
      frame.onload = resolve
      if (frame.getAttribute('src')) frame.contentWindow.location.reload()
      else frame.src = '/index.html'
    })
    await wait()
    frame.contentWindow.fetch = (url, options) => {
      calls.push([url, JSON.parse(options.body)])
      return new Promise(resolve => pending.push(resolve))
    }
  }
  const submit = () => find('form').requestSubmit()
  async function respond(status, ids, temporary = []) {
    const groups = list => list.map(id => ({ title: 'Movie ' + id, movie_ids: [id] }))
    pending.shift()(Response.json({
      status: 'ok', query: 'synthetic', k: 90, analysis_status: status,
      excluded_movies: groups(ids), turn_only_movies: groups(temporary),
      neighbors: [], recommendations: [
        { rank: 1, movie_id: '900', title: 'Test Card', votes: 2, supporters: [] },
      ],
    }))
    await wait()
  }
  sessionStorage.setItem(key, '{')
  await load()
  find('.examples button').click()
  submit()
  check(calls.length === 1 && calls[0][1].excluded_movie_ids.length === 0, 'duplicate/corrupt')
  await respond('SUCCESS', ['1', '2'])
  await load()
  check(find('.session-list').children.length === 2, 'reload')
  find('.examples button').click()
  check(calls.at(-1)[1].excluded_movie_ids.join() === '1,2', 'payload after reload')
  await respond('FAILED', ['1', '2'])
  check(text().includes('Test Card') && text().includes('Analisis penolakan film gagal'), 'fallback')
  submit()
  await wait()
  find('.session-list button').click()
  await wait()
  await respond('SUCCESS', ['1', '2', '3'])
  submit()
  check(calls.at(-1)[1].excluded_movie_ids.join() === '2', 'late response after removal')
  await wait()
  find('.session-controls .link-button').click()
  await wait()
  await respond('SUCCESS', ['2', '3'])
  check(!sessionStorage.getItem(key) && !find('.session-list') && !find('#results'), 'late reset')
  find('.examples button').click()
  check(calls.at(-1)[1].excluded_movie_ids.length === 0, 'post-reset payload')
  await respond('SUCCESS', Array.from({ length: 200 }, (_, i) => String(i)), ['500'])
  check(text().includes('Hanya disembunyikan kali ini') && text().includes('Movie 500'), 'capacity notice')
  submit()
  const ids = calls.at(-1)[1].excluded_movie_ids
  check(ids.length === 200 && !ids.includes('500'), 'capacity payload')
  check(calls.length === 6 && calls.every(([url]) => url.endsWith('/recommend')), 'request count')
}

const root = fileURLToPath(new URL('./dist/', import.meta.url))
const server = createServer((request, response) => {
  const url = request.url
  if (url === '/') {
    response.setHeader('Content-Type', 'text/html')
    return response.end(`<iframe></iframe><script>
      (${exercise.toString()})().then(() => document.body.innerText = 'PASS')
        .catch(error => document.body.innerText = error.stack)
    </script>`)
  }
  if (url !== '/index.html' && !/^[/]assets[/][a-zA-Z0-9_-]+[.](js|css)$/.test(url)) {
    response.writeHead(404).end()
    return
  }
  response.setHeader('Content-Type', url.endsWith('.js') ? 'text/javascript' :
    url.endsWith('.css') ? 'text/css' : 'text/html')
  response.end(readFileSync(join(root, url)))
})
server.listen(0, '127.0.0.1')
await new Promise(resolve => server.once('listening', resolve))
try {
  const browser = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe'
  const profile = mkdtempSync(join(tmpdir(), 'cinematch-browser-'))
  const { stdout } = await promisify(execFile)(browser, [
    '--headless', '--no-first-run', '--disable-background-networking', '--disable-gpu',
    '--user-data-dir=' + profile, '--virtual-time-budget=12000', '--dump-dom',
    'http://127.0.0.1:' + server.address().port,
  ], { timeout: 45000, windowsHide: true })
  assert.match(stdout, /<body>PASS<[/]body>/)
  console.log('PASS: reload, payload, duplicates, failure, remove, reset, stale responses, capacity')
} finally {
  server.close()
}
