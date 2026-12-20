import { Playground } from "@/components/playground/Playground";

export default function PlaygroundPage() {
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Playground</h1>
          <p>Try the models this server runs, and compare them on the same audio or the same text.</p>
        </div>
      </div>
      <Playground />
    </>
  );
}
