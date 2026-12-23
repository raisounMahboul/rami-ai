// Where the game server runs. Render sets VITE_GAME_URL; without it, it is the server on this computer.
export const GAME_URL: string = import.meta.env.VITE_GAME_URL ?? "http://localhost:8000";
