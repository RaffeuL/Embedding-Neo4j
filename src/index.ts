import { HuggingFaceTransformersEmbeddings } from '@langchain/community/embeddings/huggingface_transformers';
import {CONFIG} from './config.ts';
import { DocumentProcessor } from './documentProcessor.ts';
import { type PretrainedOptions } from '@huggingface/transformers';
import { Neo4jVectorStore } from '@langchain/community/vectorstores/neo4j_vector';
import { ChatOpenAI } from '@langchain/openai';
import { AI } from './ai.ts';
import { writeFile, mkdir } from 'node:fs/promises';

let _neo4jVectorStore = null;

async function clearAll(vectorStore: Neo4jVectorStore, nodeLabel: string) {
    console.log("Removendo documentos do Neo4j...");
    await vectorStore.query(`MATCH (n:${nodeLabel}) DETACH DELETE n`);
    console.log("Documentos removidos com sucesso.");
}
try {
    const documentProcessor = new DocumentProcessor(
        CONFIG.pdf.path,
        CONFIG.textSplitter
    );
    const documents = await documentProcessor.loadAndSplit()
    const embeddings = new HuggingFaceTransformersEmbeddings({
        model: CONFIG.embedding.modelName,
        pretrainedOptions: CONFIG.embedding.pretrainedOptions as PretrainedOptions
    });

    const nlpModel = new ChatOpenAI({
        temperature: CONFIG.openRouter.temperature,
        maxRetries: CONFIG.openRouter.maxRetries,
        modelName: CONFIG.openRouter.nlpModel,
        openAIApiKey: CONFIG.openRouter.apiKey,
        configuration: {
            baseURL: CONFIG.openRouter.url,
            defaultHeaders: CONFIG.openRouter.defaultHeaders
        }
    })
    
    _neo4jVectorStore = await Neo4jVectorStore.fromExistingGraph(
        embeddings,
        CONFIG.neo4j
    );

    clearAll(_neo4jVectorStore, CONFIG.neo4j.nodeLabel);
    for(const [index, doc] of documents.entries()) {
        console.log(`Adicionando documento ${index + 1}/${documents.length} ao Neo4j...`);
        await _neo4jVectorStore.addDocuments([doc]);
    }

    const questions = [
        "Como converter objetos JavaScript em tensores?",
        "O que é normalização de dados e por que são necessárias?",
        "Como funciona uma rede neural no TensorFlow.js?",
        "O que significa treinar uma rede neural?",
        "o que é hot enconding e quando usar?" 
    ]
    

    const ai = new AI({
        nlpModel,
        vectorStore: _neo4jVectorStore,
        debugLog: console.log,
        promptConfig: CONFIG.promptConfig,
        templateText: CONFIG.templateText,
        topK: CONFIG.similarity.topK
    });

    for (const index in questions) {
        const question = questions[index];
        console.log(`\n${'='.repeat(80)}\n`);
        const result = await ai.answerQuestion(question!);
        if(result.error) {
            console.error("Erro ao responder a pergunta:", result.error);
            continue;
        }

        console.log(`\n${result.answer}\n`);

        await mkdir(CONFIG.output.answersFolder, { recursive: true });
        const fileName = `${CONFIG.output.answersFolder}/${CONFIG.output.fileName}-${index}-${Date.now()}.md`;
        await writeFile(fileName, result.answer!);
    }

} catch (error) {
    console.error('error', error);
} finally {
    await _neo4jVectorStore?.close();
}