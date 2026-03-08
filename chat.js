import readline from "node:readline/promises";
import Groq from "groq-sdk";
import { vectorStore } from "./prepare.js";
import { stdin, stdout } from "node:process";

const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });

export async function chat() {
  const rl = readline.createInterface({ input: stdin, output: stdout });

  while (true) {
    const question = await rl.question("You: ");

    if (question === "bye") {
      break;
    }

    // retreival
    const relevantchunk = await vectorStore.similaritySearch(question, 3);

    const context = relevantchunk
      .map((chunk) => chunk.pageContent)
      .join("\n\n");

    const SYSTEM_PROMPT = `You are an assistant for question-answering tasks. 
    Use the following relevant pieces of retrieved context to answer the question. 
    If you don't know the answer, say I don't know.`;

    const userQuery = `Question: ${question}
    Relevant context: ${context}
    Answer:`;

    const completion = await groq.chat.completions.create({
      model: "llama-3.3-70b-versatile",
      messages: [
        {
          role: "system",
          content: SYSTEM_PROMPT,
        },
        {
          role: "user",
          content: userQuery,
        },
      ],
    });

    console.log(`Assistant: ${completion.choices[0].message.content}`);
  }
  rl.close();
}

chat();

