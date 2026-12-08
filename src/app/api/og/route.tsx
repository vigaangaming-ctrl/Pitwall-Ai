import { ImageResponse } from '@vercel/og';

export const runtime = 'edge';

export async function GET(request: Request) {
  const { searchParams } = new URL(request.url);

  const username = searchParams.get('username') ?? 'Fan';
  const driver = searchParams.get('driver') ?? 'Charles Leclerc #16';
  const timeSaved = searchParams.get('timeSaved') ?? '0';
  const rank = searchParams.get('rank') ?? '1';

  return new ImageResponse(
    (
      <div
        style={{
          width: '100%',
          height: '100%',
          display: 'flex',
          flexDirection: 'column',
          background: '#0f172a',
          color: '#f8fafc',
          fontFamily: 'system-ui, sans-serif',
          padding: '32px 36px 24px',
          border: '4px solid #dc2626',
          boxShadow: 'inset 0 0 0 2px rgba(148, 163, 184, 0.18)',
          position: 'relative',
          overflow: 'hidden',
        }}
      >
        <div
          style={{
            position: 'absolute',
            inset: 0,
            background:
              'radial-gradient(circle at top left, rgba(239,68,68,0.15), transparent 32%), radial-gradient(circle at bottom right, rgba(37,99,235,0.12), transparent 40%)',
          }}
        />

        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            position: 'relative',
            zIndex: 1,
            paddingBottom: '16px',
            borderBottom: '2px solid rgba(220, 38, 38, 0.9)',
          }}
        >
          <div
            style={{
              fontSize: 22,
              fontWeight: 700,
              letterSpacing: 2,
              color: '#f8fafc',
            }}
          >
            PITWALL AI // THE FAN PIT WALL
          </div>

          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              border: '2px solid #dc2626',
              background: 'rgba(220, 38, 38, 0.12)',
              color: '#fca5a5',
              fontSize: 18,
              fontWeight: 700,
              letterSpacing: 1,
              padding: '8px 14px',
              borderRadius: 999,
            }}
          >
            RANK #{rank}
          </div>
        </div>

        <div
          style={{
            position: 'relative',
            zIndex: 1,
            display: 'flex',
            flexDirection: 'column',
            marginTop: '26px',
            padding: '18px 22px',
            borderLeft: '4px solid #dc2626',
            background: 'rgba(15, 23, 42, 0.72)',
            boxShadow: '0 0 0 1px rgba(148, 163, 184, 0.14)',
            maxWidth: '760px',
          }}
        >
          <div
            style={{
              fontSize: 28,
              fontWeight: 700,
              lineHeight: 1.2,
              color: '#f8fafc',
            }}
          >
            {username}'s Pit Call for {driver}
          </div>
        </div>

        <div
          style={{
            position: 'relative',
            zIndex: 1,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            flex: 1,
            paddingTop: '10px',
            paddingBottom: '8px',
          }}
        >
          <div
            style={{
              fontSize: 76,
              lineHeight: 1,
              letterSpacing: '-0.06em',
              fontWeight: 900,
              color: '#f8fafc',
              textAlign: 'center',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            +{timeSaved}s Faster than Ferrari
          </div>
        </div>

        <div
          style={{
            position: 'relative',
            zIndex: 1,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            paddingTop: '12px',
            borderTop: '2px solid rgba(220, 38, 38, 0.85)',
          }}
        >
          <div
            style={{
              fontSize: 24,
              fontWeight: 600,
              color: '#e2e8f0',
              letterSpacing: 0.4,
            }}
          >
            Empirical Counterfactual Replay | Hungarian Grand Prix
          </div>
        </div>

        <div
          style={{
            position: 'relative',
            zIndex: 1,
            marginTop: '18px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'flex-start',
            fontSize: 18,
            fontWeight: 600,
            color: '#fca5a5',
            letterSpacing: '0.04em',
          }}
        >
          Think you can out-strategize Maranello? Play at pitwall-ai.com
        </div>
      </div>
    ),
    {
      width: 1200,
      height: 630,
    },
  );
}
