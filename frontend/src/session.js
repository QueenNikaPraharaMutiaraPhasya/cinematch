export const sessionKey = 'cinematch.exclusions.v1'

export function parseSession(raw) {
  if (!raw) return []
  const movies = JSON.parse(raw)
  if (!Array.isArray(movies) || movies.length > 200) throw new Error('Invalid session')
  const seen = new Set()
  for (const movie of movies) {
    if (typeof movie?.id !== 'string' || !/^[0-9]{1,64}$/.test(movie.id) ||
        typeof movie.title !== 'string' || !movie.title.trim() || seen.has(movie.id)) {
      throw new Error('Invalid movie')
    }
    seen.add(movie.id)
  }
  return movies
}

export function readSession() {
  try {
    return parseSession(sessionStorage.getItem(sessionKey))
  } catch {
    return []
  }
}

export function saveSession(movies) {
  try {
    if (movies.length) sessionStorage.setItem(sessionKey, JSON.stringify(movies))
    else sessionStorage.removeItem(sessionKey)
    return true
  } catch {
    return false
  }
}

export function flattenMovies(groups) {
  return groups.flatMap(({ title, movie_ids }) => movie_ids.map(id => ({ id, title })))
}
