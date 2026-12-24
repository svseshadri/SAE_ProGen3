"use client";

import { useCallback, useEffect, useSyncExternalStore } from "react";

const BOOKMARKS_KEY = "progen3_atlas_bookmarks_v1";
const RECENT_KEY = "progen3_atlas_recent_v1";
const THEME_KEY = "progen3_atlas_theme_v1";

export type RecentFeatureItem = {
  id: number;
  label: string;
  ts: number;
};

const listeners = new Set<() => void>();
function emitStoreChange() {
  for (const fn of listeners) fn();
}

function subscribeStorage(callback: () => void) {
  listeners.add(callback);
  const onStorage = () => callback();
  if (typeof window !== "undefined") {
    window.addEventListener("storage", onStorage);
  }
  return () => {
    listeners.delete(callback);
    if (typeof window !== "undefined") {
      window.removeEventListener("storage", onStorage);
    }
  };
}

function readRaw(key: string): string | null {
  if (typeof window === "undefined") return null;
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function useThemeMode() {
  const raw = useSyncExternalStore(
    subscribeStorage,
    () => readRaw(THEME_KEY),
    () => null
  );
  const dark = raw === "dark";

  useEffect(() => {
    if (typeof document !== "undefined") {
      document.documentElement.classList.toggle("dark", dark);
    }
  }, [dark]);

  const toggle = useCallback(() => {
    const next = !dark;
    try {
      window.localStorage.setItem(THEME_KEY, next ? "dark" : "light");
      document.documentElement.classList.toggle("dark", next);
    } catch {
      // ignore storage errors
    }
    emitStoreChange();
  }, [dark]);

  return { dark, toggle };
}

let cachedBookmarksRaw: string | null = null;
let cachedBookmarksVal: number[] = [];
const EMPTY_BOOKMARKS: number[] = [];

function getBookmarksSnapshot(): number[] {
  const raw = readRaw(BOOKMARKS_KEY);
  if (raw === cachedBookmarksRaw) return cachedBookmarksVal;
  cachedBookmarksRaw = raw;
  try {
    cachedBookmarksVal = raw ? (JSON.parse(raw) as number[]) : EMPTY_BOOKMARKS;
  } catch {
    cachedBookmarksVal = EMPTY_BOOKMARKS;
  }
  return cachedBookmarksVal;
}

export function useBookmarks() {
  const bookmarks = useSyncExternalStore(
    subscribeStorage,
    getBookmarksSnapshot,
    () => EMPTY_BOOKMARKS
  );

  const toggleBookmark = useCallback((id: number) => {
    const prev = getBookmarksSnapshot();
    const next = prev.includes(id) ? prev.filter((x) => x !== id) : [id, ...prev].slice(0, 50);
    try {
      window.localStorage.setItem(BOOKMARKS_KEY, JSON.stringify(next));
    } catch {
      // ignore
    }
    emitStoreChange();
  }, []);

  const isBookmarked = useCallback((id: number) => bookmarks.includes(id), [bookmarks]);

  return { bookmarks, toggleBookmark, isBookmarked };
}

let cachedRecentRaw: string | null = null;
let cachedRecentVal: RecentFeatureItem[] = [];
const EMPTY_RECENT: RecentFeatureItem[] = [];

function getRecentSnapshot(): RecentFeatureItem[] {
  const raw = readRaw(RECENT_KEY);
  if (raw === cachedRecentRaw) return cachedRecentVal;
  cachedRecentRaw = raw;
  try {
    cachedRecentVal = raw ? (JSON.parse(raw) as RecentFeatureItem[]) : EMPTY_RECENT;
  } catch {
    cachedRecentVal = EMPTY_RECENT;
  }
  return cachedRecentVal;
}

export function useRecentFeatures() {
  const recent = useSyncExternalStore(
    subscribeStorage,
    getRecentSnapshot,
    () => EMPTY_RECENT
  );

  const pushRecent = useCallback((id: number, label: string) => {
    const prev = getRecentSnapshot();
    const filtered = prev.filter((x) => x.id !== id);
    const next = [{ id, label, ts: Date.now() }, ...filtered].slice(0, 12);
    try {
      window.localStorage.setItem(RECENT_KEY, JSON.stringify(next));
    } catch {
      // ignore
    }
    emitStoreChange();
  }, []);

  return { recent, pushRecent };
}
