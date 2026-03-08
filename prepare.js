import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { PineconeStore } from "@langchain/pinecone";
import { Pinecone as PineconeClient } from "@pinecone-database/pinecone";
import dotenv from "dotenv";
import { HuggingFaceInferenceEmbeddings } from "@langchain/community/embeddings/hf";

dotenv.config({
  path: "./.env",
});

const embeddings = new HuggingFaceInferenceEmbeddings({
  apiKey: process.env.HF_TOKEN,
  model: "BAAI/bge-base-en-v1.5",
  provider: "hf-inference",
});

console.log("Embedding completed");

const pinecone = new PineconeClient();

const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);

export const vectorStore = await PineconeStore.fromExistingIndex(embeddings, {
  pineconeIndex,
  maxConcurrency: 5,
});

console.log("Store intialized");

export async function indexTheDocument(filePath) {
  const loader = new PDFLoader(filePath, { splitPages: false });

  const doc = await loader.load();
  console.log("Document load successfully");

  const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 500,
    chunkOverlap: 100,
  });

  const text = await textSplitter.splitText(doc[0].pageContent);
  console.log("Document chunking successfully!!");

  const documents = text.map((chunk) => ({
    pageContent: chunk,
    Metadata: doc[0].metadata,
  }));
  console.log("Document arr created successfully!!");

  await vectorStore.addDocuments(documents);
  console.log("Document stored successfully!!");
}
// next - use bigger model of 1536 dimension, this hface model has only 768D, embeddings are not accurate
