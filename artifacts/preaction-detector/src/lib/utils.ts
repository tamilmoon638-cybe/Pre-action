import { type ClassValue, clsx } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

// Generate an ID for local use before saving
export function generateId() {
  return Math.random().toString(36).substring(2, 9);
}

// Format date to ISO short time
export function formatTime(date: string | Date) {
  const d = new Date(date);
  return d.toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit', fractionalSecondDigits: 2 });
}
