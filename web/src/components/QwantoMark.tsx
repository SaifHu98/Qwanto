import { useId } from "react"

interface QwantoMarkProps {
  size?: number
  className?: string
  glow?: boolean
}

export function QwantoMark({ size = 36, className, glow = true }: QwantoMarkProps) {
  const uid = useId().replace(/:/g, "")
  const ringId = `qwn-ring-${uid}`
  const wingId = `qwn-wing-${uid}`
  const bodyId = `qwn-body-${uid}`

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      fill="none"
      className={className}
      aria-hidden="true"
      style={glow ? { filter: "drop-shadow(0 0 12px rgba(45, 212, 191, 0.34))" } : undefined}
    >
      <defs>
        <linearGradient id={ringId} x1="6" y1="6" x2="58" y2="58" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#2dd4bf" />
          <stop offset="55%" stopColor="#38bdf8" />
          <stop offset="100%" stopColor="#a78bfa" />
        </linearGradient>
        <linearGradient id={wingId} x1="16" y1="14" x2="46" y2="38" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#2dd4bf" />
          <stop offset="100%" stopColor="#38bdf8" />
        </linearGradient>
        <linearGradient id={bodyId} x1="20" y1="24" x2="42" y2="48" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#34d399" />
          <stop offset="100%" stopColor="#0ea5e9" />
        </linearGradient>
      </defs>
      <circle cx="32" cy="32" r="29" fill="#07131a" stroke={`url(#${ringId})`} strokeWidth="2.2" />
      <circle cx="32" cy="32" r="24" fill="rgba(45, 212, 191, 0.06)" />
      {/* Stylized soaring hummingbird */}
      <path d="M16 33C21 19 33 13 43 15C40 24 34 31 23 36Z" fill={`url(#${wingId})`} />
      <path d="M22 36C27 29 36 27 42 30C40 37 32 43 21 44Z" fill={`url(#${bodyId})`} />
      <path d="M38 29L51 40L36 33Z" fill="#f1f5f9" />
      <circle cx="36" cy="24" r="1.8" fill="#061017" />
    </svg>
  )
}
