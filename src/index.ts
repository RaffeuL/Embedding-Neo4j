import { HuggingFaceTransformersEmbeddings } from '@langchain/community/embeddings/huggingface_transformers';
import {CONFIG} from './config.ts';
import { DocumentProcessor } from './documentProcessor.ts';
import { type PretrainedOptions } from '@huggingface/transformers';
import { Neo4jVectorStore } from '@langchain/community/vectorstores/neo4j_vector';
import { displayResults } from './util.ts';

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
        "oque é tensorFlow?" 
    ]

    for (const question of questions) {
        console.log(`\n${'='.repeat(80)}\n`);
        console.log(`Pergunta: ${question}`);

        const results = await _neo4jVectorStore.similaritySearch(question, CONFIG.similarity.topK);

        console.log(`Resultados encontrados: ${results.length}`);
        displayResults(results);

    }

} catch (error) {
    console.error('error', error);
} finally {
    await _neo4jVectorStore?.close();
}