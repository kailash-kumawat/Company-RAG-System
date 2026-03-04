import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { InferenceClient } from "@huggingface/inference";

const client = new InferenceClient(process.env.HF_TOKEN);

const output = await client.featureExtraction({
  model: "Qwen/Qwen3-Embedding-0.6B",
  inputs: "Today is a sunny day and I will get some ice cream.",
  provider: "hf-inference",
});

console.log(output);

export async function indexTheDocument(filePath) {
  const loader = new PDFLoader(filePath, { splitPages: false });

  const doc = await loader.load();

  const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 500,
    chunkOverlap: 100,
  });

  const text = await textSplitter.splitText(doc[0].pageContent);
  console.log(text.length);
}
