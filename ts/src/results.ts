import * as fs from 'fs';
import * as path from 'path';

interface Metrics {
  train_loss: number[];
  train_accuracy: number[];
  test_loss: number;
  test_accuracy: number;
  random_seed: number;
}

function readMetrics(filePath: string): Metrics {
  const data = fs.readFileSync(filePath, 'utf-8');
  return JSON.parse(data);
}

function displayMetrics(metrics: Metrics): void {
  console.log('Model Training and Evaluation Results');
  console.log('-------------------------------------');
  console.log(`Final Test Loss: ${metrics.test_loss.toFixed(4)}`);
  console.log(`Final Test Accuracy: ${metrics.test_accuracy.toFixed(2)}%`);
  console.log('\nPer-Epoch Training Loss:');
  metrics.train_loss.forEach((loss, index) => {
    console.log(`Epoch ${index + 1}: Loss = ${loss.toFixed(4)}`);
  });
}

const metricsPath = path.join(__dirname, '../../results/metrics.json');
const metrics = readMetrics(metricsPath);
displayMetrics(metrics);
