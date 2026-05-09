const tf = require('@tensorflow/tfjs-node');
const { ChromaClient } = require('chromadb');
const fs = require('fs');
const path = require('path');

const normalize = (value, min, max) => {
  const v = isNaN(value) || value == null ? (min + max) / 2 : value;
  return (v - min) / ((max - min) || 1);
}
const sanitizeKey = k => k.normalize('NFD').replace(/[̀-ͯ]/g, '').replace(/\s+/g, '')
const oneHotWeighted = (index, length, weight = 0) =>
  tf.oneHot(index, length).cast('float32').mul(weight)

function encodeHome(home, context) {

  const ref = home.Referencia;

  const price      = tf.tensor1d([normalize(parseFloat(home.ValorVenda),      context.ranges['ValorVenda'].min,      context.ranges['ValorVenda'].max)]);
  const rooms      = tf.tensor1d([normalize(parseFloat(home.Quartos),          context.ranges['Quartos'].min,         context.ranges['Quartos'].max)]);
  const bathrooms  = tf.tensor1d([normalize(parseFloat(home.Banheiros),        context.ranges['Banheiros'].min,       context.ranges['Banheiros'].max)]);
  const suites     = tf.tensor1d([normalize(parseFloat(home.Suites),           context.ranges['Suites'].min,          context.ranges['Suites'].max)]);
  const garage     = tf.tensor1d([normalize(parseFloat(home.VagasdeGaragem),   context.ranges['VagasdeGaragem'].min,  context.ranges['VagasdeGaragem'].max)]);
  const age         = tf.tensor1d([context.rangesBuyersHomes.ageNorm[ref]          ?? 0.5]);
  const salaryIncome= tf.tensor1d([context.rangesBuyersHomes.salaryIncomeNorm[ref] ?? 0.5]);
  const familySize  = tf.tensor1d([context.rangesBuyersHomes.familySizeNorm[ref]   ?? 0.5]);
  const carCount    = tf.tensor1d([context.rangesBuyersHomes.carCountNorm[ref]     ?? 0.5]);

  const neighborhood = oneHotWeighted(
    context.neighborhoodIndex[home.Bairro],
    context.neighborhoods.length,
    0.15
  )

  return tf.concat1d(
    [price, rooms, bathrooms, suites, garage, age, salaryIncome, familySize, carCount, neighborhood]
  )
}


function encodeUser(user, context) {
  if (user.casas_compradas.length) {
    return tf.stack(
      user.casas_compradas.map(p => {
        const home = context.homes.find(h => h.Referencia === p.referencia);
        return encodeHome(home, context);
      })
    )
      .mean(0)
      .reshape([1, context.dimensions]);
  }
  return tf.concat1d([
    tf.zeros([1]),  // price
    tf.zeros([1]),  // rooms
    tf.zeros([1]),  // bathrooms
    tf.zeros([1]),  // suites
    tf.zeros([1]),  // garage
    tf.tensor1d([normalize(user.idade,             context.rangesBuyers['idade'].min,             context.rangesBuyers['idade'].max)]),
    tf.tensor1d([normalize(user.renda_salarial,    context.rangesBuyers['renda_salarial'].min,    context.rangesBuyers['renda_salarial'].max)]),
    tf.tensor1d([normalize(user.tamanho_familia,   context.rangesBuyers['tamanho_familia'].min,   context.rangesBuyers['tamanho_familia'].max)]),
    tf.tensor1d([normalize(user.quantidade_carros, context.rangesBuyers['quantidade_carros'].min, context.rangesBuyers['quantidade_carros'].max)]),
    tf.zeros([context.neighborhoods.length]),  // neighborhood
  ]).reshape([1, context.dimensions]);
}

function loadData() {
  const csvRaw = fs.readFileSync(path.join(__dirname, 'data', 'casas_ponta_grossa.csv'), 'utf-8');
  const [header, ...rows] = csvRaw.trim().split('\n');
  const keys = header.split(',').map(k => sanitizeKey(k.trim()));
  const casas = rows.map(row => {
    const values = row.split(',').map(v => v.trim());
    return Object.fromEntries(keys.map((k, i) => [k, values[i]]));
  });

  const compradores = JSON.parse(
    fs.readFileSync(path.join(__dirname, 'data', 'compradores.json'), 'utf-8')
  );

  return { casas, compradores };
}

function makeContext() {
  const data = loadData();
  const buyers = data.compradores;
  const buyerRefs = new Set(buyers.flatMap(u => u.casas_compradas.map(p => p.referencia)));
  const homes = data.casas.filter(h => buyerRefs.has(h.Referencia));

  const numericCols = ['Quartos', 'Banheiros', 'Suites', 'VagasdeGaragem', 'ValorVenda'];
  const ranges = {};
  for (const col of numericCols) {
    const vals = homes.map(h => parseFloat(h[col])).filter(v => !isNaN(v));
    const min = Math.min(...vals);
    const max = Math.max(...vals);
    const med = (min + max) / 2;
    ranges[col] = { min, max, med };
  }

  const numericColsBuyers = ['idade', 'renda_salarial', 'tamanho_familia', 'quantidade_carros'];
  const rangesBuyers = {};
  for (const col of numericColsBuyers) {
    const vals = buyers.map(h => parseFloat(h[col])).filter(v => !isNaN(v));
    const min = Math.min(...vals);
    const max = Math.max(...vals);
    const med = (min + max) / 2;
    rangesBuyers[col] = { min, max, med };
  }




  const neighborhoods = [...new Set(homes.map(p => p.Bairro))];

  const neighborhoodIndex = Object.fromEntries(
    neighborhoods.map((neighborhood, index) => [neighborhood, index])
  );
  
  const rangesBuyersHomes = {
    ageSums: {}, ageCounts: {}, ageMed: {}, ageNorm: {},
    salaryIncomeSums: {}, salaryIncomeCounts: {}, salaryIncomeMed: {}, salaryIncomeNorm: {},
    familySizeSums: {}, familySizeCounts: {}, familySizeMed: {}, familySizeNorm: {},
    carCountSums: {}, carCountCounts: {}, carCountMed: {}, carCountNorm: {},
  };
  buyers.forEach(user => {
    user.casas_compradas.forEach(purchased_houses => {
      const ref = purchased_houses.referencia;

      rangesBuyersHomes.ageSums[ref] = (rangesBuyersHomes.ageSums[ref] || 0) + user.idade;
      rangesBuyersHomes.ageCounts[ref] = (rangesBuyersHomes.ageCounts[ref] || 0) + 1;
      rangesBuyersHomes.ageMed[ref] = rangesBuyersHomes.ageSums[ref] / rangesBuyersHomes.ageCounts[ref];
      rangesBuyersHomes.ageNorm[ref] = normalize(rangesBuyersHomes.ageMed[ref], rangesBuyers['idade'].min, rangesBuyers['idade'].max);

      rangesBuyersHomes.salaryIncomeSums[ref] = (rangesBuyersHomes.salaryIncomeSums[ref] || 0) + user.renda_salarial;
      rangesBuyersHomes.salaryIncomeCounts[ref] = (rangesBuyersHomes.salaryIncomeCounts[ref] || 0) + 1;
      rangesBuyersHomes.salaryIncomeMed[ref] = rangesBuyersHomes.salaryIncomeSums[ref] / rangesBuyersHomes.salaryIncomeCounts[ref];
      rangesBuyersHomes.salaryIncomeNorm[ref] = normalize(rangesBuyersHomes.salaryIncomeMed[ref], rangesBuyers['renda_salarial'].min, rangesBuyers['renda_salarial'].max);

      rangesBuyersHomes.familySizeSums[ref] = (rangesBuyersHomes.familySizeSums[ref] || 0) + user.tamanho_familia;
      rangesBuyersHomes.familySizeCounts[ref] = (rangesBuyersHomes.familySizeCounts[ref] || 0) + 1;
      rangesBuyersHomes.familySizeMed[ref] = rangesBuyersHomes.familySizeSums[ref] / rangesBuyersHomes.familySizeCounts[ref];
      rangesBuyersHomes.familySizeNorm[ref] = normalize(rangesBuyersHomes.familySizeMed[ref], rangesBuyers['tamanho_familia'].min, rangesBuyers['tamanho_familia'].max);

      rangesBuyersHomes.carCountSums[ref] = (rangesBuyersHomes.carCountSums[ref] || 0) + user.quantidade_carros;
      rangesBuyersHomes.carCountCounts[ref] = (rangesBuyersHomes.carCountCounts[ref] || 0) + 1;
      rangesBuyersHomes.carCountMed[ref] = rangesBuyersHomes.carCountSums[ref] / rangesBuyersHomes.carCountCounts[ref];
      rangesBuyersHomes.carCountNorm[ref] = normalize(rangesBuyersHomes.carCountMed[ref], rangesBuyers['quantidade_carros'].min, rangesBuyers['quantidade_carros'].max);
    })
  })

  return { homes, buyers, ranges, rangesBuyers, rangesBuyersHomes, neighborhoods, neighborhoodIndex, dimensions: 9 + neighborhoods.length };
}

function createTrainingData(context) {
  
  const inputs = []
  const labels = []
  context.buyers
    .filter(u => u.casas_compradas.length)
    .forEach(user => {
      const userVector = encodeUser(user, context).dataSync()
      context.homes.forEach(home => {
        const productVector = encodeHome(home, context).dataSync()

        const label = user.casas_compradas.some(
          p => p.referencia === home.Referencia
        ) ? 1 : 0;
        inputs.push([...userVector, ...productVector]);
        labels.push(label);
      })
    });

  return {
    xs: tf.tensor2d(inputs),
    ys: tf.tensor2d(labels, [labels.length, 1]),
    inputDimension: context.dimensions * 2,
  };
}

async function configureNeuralNetAndTrain(trainData) {

  const model = tf.sequential();
  model.add(tf.layers.dense({ inputShape: [trainData.inputDimension], units: 128, activation: 'relu' }))
  model.add(tf.layers.dropout({ rate: 0.3 }))
  model.add(tf.layers.dense({ units: 64, activation: 'relu' }))
  model.add(tf.layers.dropout({ rate: 0.2 }))
  model.add(tf.layers.dense({ units: 32, activation: 'relu' }))
  model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }))

  model.compile({
    optimizer: tf.train.adam(0.001),
    loss: 'binaryCrossentropy',
    metrics: ['accuracy']
  })

  const positivos = trainData.ys.dataSync().filter(v => v === 1).length;
  const total = trainData.ys.shape[0];
  const ratio = Math.round((total - positivos) / positivos);

  await model.fit(trainData.xs, trainData.ys, {
    epochs: 100,
    batchSize: 32,
    shuffle: true,
    validationSplit: 0.2,
    classWeight: { 0: 1, 1: ratio },
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        console.log(`epoch ${String(epoch + 1).padStart(3)} | loss: ${logs.loss.toFixed(4)} | acc: ${(logs.acc ?? logs.accuracy ?? 0).toFixed(4)} | val_loss: ${logs.val_loss.toFixed(4)} | val_acc: ${(logs.val_acc ?? logs.val_accuracy ?? 0).toFixed(4)}`);
      }
    }
  })

  return model
}


async function recommend(user, label, collection, model, ctx, exclude = []) {
  const userVector = encodeUser(user, ctx).dataSync();

  const result = await collection.query({
    queryEmbeddings: [Array.from(userVector)],
    nResults: 100,
  });

  const candidates = result.ids[0]
    .filter(name => !exclude.includes(name))
    .map(name => ctx.homeVectors.find(h => h.name === name));

  const inputs = candidates.map(({ vector }) => [...userVector, ...vector]);
  const scores = model.predict(tf.tensor2d(inputs)).dataSync();

  const recs = candidates
    .map((h, i) => ({ ...h.meta, name: h.name, score: scores[i] }))
    .sort((a, b) => b.score - a.score);

  console.log(`\n=== Recomendações para ${label} ===`);
  recs.slice(0, 10).forEach((item, i) => {
    console.log(`${String(i + 1).padStart(2)}. [${(item.score * 100).toFixed(1)}%] ${item.name} | Bairro: ${item.Bairro} | Valor: R$ ${Number(item.ValorVenda).toLocaleString('pt-BR')} | ${item.Quartos}q ${item.Banheiros}bh ${item.VagasdeGaragem}vg`);
  });
}

async function main() {
  const ctx = makeContext();
  ctx.homeVectors = ctx.homes.map(home => {
    return {
      name: home.Referencia,
      meta: { ...home },
      vector: encodeHome(home, ctx).dataSync()
    }
  })


  
  const client = new ChromaClient({ path: 'http://chromadb:8000' });
  const collection = await client.getOrCreateCollection({
    name: 'homes',
    metadata: { 'hnsw:space': 'cosine' },
  });
  await collection.upsert({
    ids:        ctx.homeVectors.map(h => h.name),
    embeddings: ctx.homeVectors.map(h => Array.from(h.vector)),
    metadatas:  ctx.homeVectors.map(h => h.meta),
  });
  console.log(`${ctx.homeVectors.length} vetores de casas salvos no ChromaDB.`);

  const modelPath = 'file://./model';
  let model;
  if (fs.existsSync('./model/model.json')) {
    console.log('Carregando modelo salvo...');
    model = await tf.loadLayersModel(modelPath + '/model.json');
    model.compile({ optimizer: tf.train.adam(0.001), loss: 'binaryCrossentropy', metrics: ['accuracy'] });
  } else {
    const trainData = createTrainingData(ctx);
    model = await configureNeuralNetAndTrain(trainData);
    await model.save(modelPath);
    console.log('Modelo salvo em ./model/');
  }
  

  const isaac = {
    nome: 'Isaac',
    idade: 30,
    tamanho_familia: 2,
    quantidade_carros: 2,
    renda_salarial: 15000,
    casas_compradas: [],
  };

  const carlos = {
    nome: 'Carlos',
    idade: 42,
    tamanho_familia: 4,
    quantidade_carros: 2,
    renda_salarial: 14000.00,
    casas_compradas: [{ referencia: '149078-4' }],
  };

  const karol = {
    nome: 'Karol',
    idade: 25,
    tamanho_familia: 1,
    quantidade_carros: 1,
    renda_salarial: 5000,
    casas_compradas: [],
  };

  await recommend(isaac, 'Isaac', collection, model, ctx);
  await recommend(carlos, 'Carlos (já tem 132860-4)', collection, model, ctx, ['132860-4']);
  await recommend(karol, 'Karol', collection, model, ctx);
}

main();
