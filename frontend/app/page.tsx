import StrategyBuilder from "@/components/StrategyBuilder";

export default function HomePage() {
  return (
    <main className="min-h-screen bg-[#0B0D11] px-3 pb-24 pt-3 sm:px-5 md:pb-8 lg:px-8">
      <div className="mx-auto max-w-[1800px]">
        <section>
          <StrategyBuilder />
        </section>
      </div>
    </main>
  );
}
