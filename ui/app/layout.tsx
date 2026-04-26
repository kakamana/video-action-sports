import "./globals.css";

export const metadata = {
  title: "Video Action Recognition (Sports)",
  description: "Classify a 16-frame clip into running / spinning / jumping / kicking / stationary",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
