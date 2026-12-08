import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  metadataBase: new URL("https://pitwall-ai.com"),
  title: "Pitwall AI",
  description: "F1 strategy dashboard and race simulation cockpit",
  openGraph: {
    title: "Pitwall AI",
    description: "F1 strategy dashboard and race simulation cockpit",
    type: "website",
    images: [
      {
        url: "/api/og",
        width: 1200,
        height: 630,
        alt: "Pitwall AI strategy replay",
      },
    ],
  },
  twitter: {
    card: "summary_large_image",
    title: "Pitwall AI",
    description: "F1 strategy dashboard and race simulation cockpit",
    images: ["/api/og"],
  },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
      suppressHydrationWarning
    >
      <body className="min-h-full bg-[#0B0D11] text-slate-100 antialiased">{children}</body>
    </html>
  );
}
