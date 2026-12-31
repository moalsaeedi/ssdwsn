import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.environ.setdefault('SSDWSN_MODE','enhanced')
from ssdwsn.util.mode import Config, Mode, report_times, should_drop_for_delay, side_channel_cost, aggregation_entry_expired
from ssdwsn.data.neighbor import neighbor_pages, reassemble_neighbors
from ssdwsn.data.battery import Dischargable
from ssdwsn.openflow.entry import Entry, expire_flow_entries, select_flow_match
from ssdwsn.openflow.window import Window
from ssdwsn.openflow.stat import Stat
from ssdwsn.app.utilts import clip_unit_action, decode_forecast

class T(unittest.TestCase):
 def test_reporting(self):
  self.assertEqual(report_times(1.5,6,Config(mode=Mode.ENHANCED)),[1.5,3.0,4.5,6.0])
  self.assertEqual(report_times(1.5,6,Config(mode=Mode.LEGACY)),[1.5])
 def test_neighbours(self):
  pages=neighbor_pages(list(range(60)),Config(mode=Mode.ENHANCED))
  self.assertEqual([len(p['neighbours']) if 'neighbours' in p else len(p.get('neighbors',[])) for p in pages],[26,26,8])
  self.assertEqual(len(reassemble_neighbors(pages)),60)
  lp=neighbor_pages(list(range(60)),Config(mode=Mode.LEGACY)); self.assertEqual(len(reassemble_neighbors(lp)),0)
 def test_energy_side_delay_agg(self):
  b=Dischargable(100000,Config(mode=Mode.ENHANCED)); self.assertGreater(b.transmitRadio(nbytes=125),0)
  self.assertFalse(should_drop_for_delay(1000,Config(mode=Mode.ENHANCED)))
  self.assertTrue(should_drop_for_delay(1000,Config(mode=Mode.LEGACY)))
  self.assertTrue(aggregation_entry_expired(0,100,Config(mode=Mode.ENHANCED)))
  allowed,delay,charge=side_channel_cost(125,Config(mode=Mode.ENHANCED,side_channel=True)); self.assertTrue(allowed); self.assertGreater(charge,0)
 def test_expiry_and_match(self):
  e=Entry(windows=[],actions=[]); e.setStats(Stat()); e.getStats().setIdle(5)
  table={'.*':e}; self.assertEqual(expire_flow_entries(table,10,mode='legacy'),[])
  self.assertIn('.*',table); removed=expire_flow_entries(table,10,mode='enhanced'); self.assertEqual(removed,['.*'])
  self.assertIsNone(select_flow_match({}, {'src':1,'dst':2,'typ':3}, mode='enhanced'))
 def test_ppo_helpers_and_seed(self):
  self.assertEqual(list(clip_unit_action([-1,0.5,2])),[0,0.5,1])
  self.assertEqual(list(decode_forecast([10,10],[0.5,-0.5])),[15.0,5.0])
  a=Config(seed=7).rng('x').random(); b=Config(seed=7).rng('x').random(); self.assertEqual(a,b)
if __name__=='__main__': unittest.main()
