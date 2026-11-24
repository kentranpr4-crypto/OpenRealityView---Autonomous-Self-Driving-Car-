import './styles.css';
import { Dashboard } from './views/dashboard';

const root = document.getElementById('app');
if (!root) {
  throw new Error('missing #app element');
}
void new Dashboard(root).start();
