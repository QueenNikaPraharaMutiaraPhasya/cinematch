import { test } from 'node:test'
import assert from 'node:assert/strict'
import { flattenMovies, parseSession, readSession, saveSession } from './src/session.js'

test('groups retain individual IDs and the maximum is 200', () => {
  const movies = flattenMovies([{ title: 'Remake', movie_ids: ['1', '2'] }])
  assert.deepEqual(movies.map(movie => movie.id), ['1', '2'])
  const full = Array.from({ length: 200 }, (_, i) => ({ id: String(i), title: 'Title' }))
  assert.deepEqual(parseSession(JSON.stringify(full)), full)
  assert.throws(() => parseSession(JSON.stringify([...full, { id: '201', title: 'Extra' }])))
})

test('rejects malformed entries and duplicates', () => {
  const movie = { id: '7', title: 'Title' }
  for (const value of [null, {}, [null], [movie, movie], [{ ...movie, id: 'bad' }], [{ id: '2' }]]) {
    assert.throws(() => parseSession(JSON.stringify(value)))
  }
})

test('invalid JSON and inaccessible storage are safe', () => {
  Object.defineProperty(globalThis, 'sessionStorage', { configurable: true, value: { getItem: () => '{' } })
  assert.deepEqual(readSession(), [])
  assert.equal(saveSession([]), false)
  delete globalThis.sessionStorage
})
