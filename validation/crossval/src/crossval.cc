// Cross-validation subset: IEEE 802.15.4 (lr-wpan CSMA/CA) + 6LoWPAN + IPv6/UDP
// in ns-3.41, replaying the fastsim/legacy traffic subset on archived topologies.
// Routing: static host route to sink via BFS parent (DODAG-parent proxy;
// ns-3.41 mainline has no RPL module). Controller is not simulated; delivered
// data+reports are counted as the controller-in proxy (see CROSS_VALIDATION.md).
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/lr-wpan-module.h"
#include "ns3/sixlowpan-module.h"
#include "ns3/mobility-module.h"
#include "ns3/propagation-module.h"
#include "ns3/spectrum-module.h"
#include "ns3/applications-module.h"
#include "ns3/ipv6-l3-protocol.h"
#include "ns3/ndisc-cache.h"
#include "ns3/ipv6-interface.h"
#include <fstream>
#include <sstream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <map>
using namespace ns3;

struct NodeInfo { double x, y; int isSink; int parent; int hops; std::vector<int> neigh; };
static std::vector<NodeInfo> g_nodes;
static int g_sink = 0;
static double g_dur = 600.0;
static std::string g_mode = "jitter-broadcast"; // or legacy-sync-fanout
static std::vector<Ptr<Socket>> g_sock;
static std::vector<Ptr<Socket>> g_beaconSock;
static std::vector<Ipv6Address> g_addr;      // global
static std::vector<Ipv6Address> g_lladdr;    // link-local
static Ptr<UniformRandomVariable> g_uni;
static Ptr<ExponentialRandomVariable> g_exp;

// counters
static uint64_t genData=0, genReport=0, genBeacon=0;
static uint64_t delData=0, delReport=0, delBeacon=0;
static std::vector<double> delayDataMs, delayReportMs;
static std::vector<uint64_t> macTx, macRx, macTxBytes, macRxBytes, macTxDrop, macRxDrop, phyRxEnd;
static std::vector<uint64_t> macRxAddr, macRxAddrBytes;
static std::vector<Mac16Address> g_shortAddr;
static std::vector<Mac64Address> g_extAddr;
static std::vector<uint32_t> seqCtr;
static uint64_t ipForwarded=0, ipDropped=0;
static std::map<int,uint64_t> ipDropReason;

static Ptr<Packet> MakePkt(uint8_t type, uint16_t src, uint32_t seq, uint32_t payloadSize) {
  std::vector<uint8_t> buf(payloadSize, 0xAB);
  buf[0] = type;
  buf[1] = src >> 8; buf[2] = src & 0xff;
  for (int i=0;i<4;i++) buf[3+i] = (seq >> (24-8*i)) & 0xff;
  uint64_t us = (uint64_t)Simulator::Now().GetMicroSeconds();
  for (int i=0;i<8;i++) buf[7+i] = (us >> (56-8*i)) & 0xff;
  return Create<Packet>(buf.data(), payloadSize);
}
static void Recv(Ptr<Socket> sock) {
  Ptr<Packet> p; Address from;
  while ((p = sock->RecvFrom(from))) {
    if (p->GetSize() < 15) continue;
    std::vector<uint8_t> buf(p->GetSize());
    p->CopyData(buf.data(), buf.size());
    uint64_t us = 0; for (int i=0;i<8;i++) us = (us<<8) | buf[7+i];
    double delayMs = (Simulator::Now().GetMicroSeconds() - (double)us) / 1000.0;
    if (buf[0]==1) { delData++; delayDataMs.push_back(delayMs); }
    else if (buf[0]==2) { delReport++; delayReportMs.push_back(delayMs); }
    else if (buf[0]==3) { delBeacon++; }
  }
}
static void SendData(int idx);
static void SendReport(int idx);
static void SendBeacon(int idx);
static void SendData(int idx) {
  if (Simulator::Now().GetSeconds() >= g_dur) return;
  genData++;
  g_sock[idx]->SendTo(MakePkt(1, idx, seqCtr[idx]++, 20), 0,
                      Inet6SocketAddress(g_addr[g_sink], 9999));
  Simulator::Schedule(Seconds(g_exp->GetValue()), &SendData, idx);
}
static void SendReport(int idx) {
  if (Simulator::Now().GetSeconds() >= g_dur) return;
  genReport++;
  g_sock[idx]->SendTo(MakePkt(2, idx, seqCtr[idx]++, 50), 0,
                      Inet6SocketAddress(g_addr[g_sink], 9999));
  Simulator::Schedule(Seconds(5.0), &SendReport, idx);
}
static void SendBeacon(int idx) {
  if (Simulator::Now().GetSeconds() >= g_dur) return;
  if (g_mode == "legacy-sync-fanout") {
    for (int nb : g_nodes[idx].neigh) {
      if (g_nodes[nb].hops <= g_nodes[idx].hops) continue; // fastsim beacon fanout: farther neighbours only
      genBeacon++;
      g_sock[idx]->SendTo(MakePkt(3, idx, seqCtr[idx]++, 12), 0,
                          Inet6SocketAddress(g_lladdr[nb], 9999));
    }
  } else {
    genBeacon++;
    g_beaconSock[idx]->SendTo(MakePkt(3, idx, seqCtr[idx]++, 12), 0,
                        Inet6SocketAddress(Ipv6Address("ff02::1"), 9999));
  }
  Simulator::Schedule(Seconds(5.0), &SendBeacon, idx);
}
// MAC/PHY trace callbacks (bound with node index)
static void MacTxCb(int idx, Ptr<const Packet> p) { macTx[idx]++; macTxBytes[idx]+=p->GetSize(); }
static void MacRxCb(int idx, Ptr<const Packet> p) {
  macRx[idx]++; macRxBytes[idx]+=p->GetSize();
}
static void MacPromiscRxCb(int idx, Ptr<const Packet> p) {
  LrWpanMacHeader hdr; p->PeekHeader(hdr);
  bool addressed = false;
  if (hdr.GetDstAddrMode() == 2) {
    uint8_t b[2]; hdr.GetShortDstAddr().CopyTo(b);
    // 0x8000-range short addresses are 6LoWPAN multicast mappings (e.g. ff02::1 -> 80:01)
    addressed = (hdr.GetShortDstAddr() == g_shortAddr[idx]) ||
                (hdr.GetShortDstAddr() == Mac16Address("ff:ff")) || (b[0] & 0x80);
  }
  else if (hdr.GetDstAddrMode() == 3)
    addressed = (hdr.GetExtDstAddr() == g_extAddr[idx]) ||
                (hdr.GetExtDstAddr() == Mac64Address("ff:ff:ff:ff:ff:ff:ff:ff"));
  if (addressed) { macRxAddr[idx]++; macRxAddrBytes[idx] += p->GetSize(); }
}
static void MacTxDropCb(int idx, Ptr<const Packet> p) { macTxDrop[idx]++; }
static void MacRxDropCb(int idx, Ptr<const Packet> p) { macRxDrop[idx]++; }
static void PhyRxEndCb(int idx, Ptr<const Packet> p, double sinr) { phyRxEnd[idx]++; }

static double Mean(const std::vector<double>& v){ if(v.empty()) return 0; double s=0; for(double x:v)s+=x; return s/v.size(); }
static double P95(std::vector<double> v){ if(v.empty()) return 0; std::sort(v.begin(),v.end()); return v[(size_t)(0.95*(v.size()-1))]; }

int main(int argc, char* argv[]) {
  std::string topoFile; uint32_t seed = 5;
  CommandLine cmd;
  cmd.AddValue("topo", "topology CSV: idx,x,y,isSink,parent,neigh(; separated)", topoFile);
  cmd.AddValue("dur", "simulated seconds", g_dur);
  cmd.AddValue("mode", "jitter-broadcast | legacy-sync-fanout", g_mode);
  cmd.AddValue("seed", "RNG seed/run", seed);
  cmd.Parse(argc, argv);
  RngSeedManager::SetSeed(seed); RngSeedManager::SetRun(seed);

  std::ifstream in(topoFile); std::string line; std::getline(in, line); // header
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::stringstream ss(line); std::string f; NodeInfo n; int idx;
    std::getline(ss,f,','); idx=std::stoi(f);
    std::getline(ss,f,','); n.x=std::stod(f);
    std::getline(ss,f,','); n.y=std::stod(f);
    std::getline(ss,f,','); n.isSink=std::stoi(f);
    std::getline(ss,f,','); n.parent=std::stoi(f);
    std::getline(ss,f,','); n.hops=std::stoi(f);
    std::getline(ss,f,',');
    std::stringstream ns(f); std::string t;
    while (std::getline(ns,t,';')) if(!t.empty()) n.neigh.push_back(std::stoi(t));
    if ((int)g_nodes.size() <= idx) g_nodes.resize(idx+1);
    g_nodes[idx]=n; if (n.isSink) g_sink=idx;
  }
  uint32_t N = g_nodes.size();
  macTx.assign(N,0); macRx.assign(N,0); macTxBytes.assign(N,0); macRxBytes.assign(N,0);
  macRxAddr.assign(N,0); macRxAddrBytes.assign(N,0);
  macTxDrop.assign(N,0); macRxDrop.assign(N,0); phyRxEnd.assign(N,0); seqCtr.assign(N,0);

  NodeContainer nodes; nodes.Create(N);
  MobilityHelper mob;
  mob.SetMobilityModel("ns3::ConstantPositionMobilityModel");
  mob.Install(nodes);
  for (uint32_t i=0;i<N;i++)
    nodes.Get(i)->GetObject<MobilityModel>()->SetPosition(Vector(g_nodes[i].x, g_nodes[i].y, 0));

  // Unit-disk channel matching fastsim ant_range=100 m; interference still modelled.
  Ptr<SingleModelSpectrumChannel> channel = CreateObject<SingleModelSpectrumChannel>();
  Ptr<RangePropagationLossModel> prop = CreateObject<RangePropagationLossModel>();
  prop->SetAttribute("MaxRange", DoubleValue(100.0));
  channel->AddPropagationLossModel(prop);
  channel->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());

  LrWpanHelper lrWpan;
  lrWpan.SetChannel(channel);
  NetDeviceContainer lrwpanDev = lrWpan.Install(nodes);
  lrWpan.CreateAssociatedPan(lrwpanDev, 10);
  SixLowPanHelper sixlowpan;
  NetDeviceContainer devices = sixlowpan.Install(lrwpanDev);
  InternetStackHelper internet;
  internet.SetIpv4StackInstall(false);
  Ipv6StaticRoutingHelper staticRouting;
  internet.SetRoutingHelper(staticRouting);
  internet.Install(nodes);
  Ipv6AddressHelper ipv6;
  ipv6.SetBase(Ipv6Address("fd00::"), Ipv6Prefix(64));
  Ipv6InterfaceContainer ifaces = ipv6.Assign(devices);
  for (uint32_t i=0;i<N;i++) {
    ifaces.SetForwarding(i, true);
    nodes.Get(i)->GetObject<Ipv6>()->SetAttribute("IpForward", BooleanValue(true));
    g_addr.push_back(ifaces.GetAddress(i, 1));
    g_lladdr.push_back(ifaces.GetAddress(i, 0));
  }
  // Static DODAG-parent routes to sink; direct routes to neighbours for fanout beacons.
  for (uint32_t i=0;i<N;i++) {
    Ptr<Ipv6> ip6 = nodes.Get(i)->GetObject<Ipv6>();
    Ptr<Ipv6StaticRouting> sr = Ipv6RoutingHelper::GetRouting<Ipv6StaticRouting>(ip6->GetRoutingProtocol());
    uint32_t iface = ifaces.GetInterfaceIndex(i);
    if ((int)i == g_sink) continue;
    if (g_nodes[i].parent >= 0)
      sr->AddHostRouteTo(g_addr[g_sink], g_addr[g_nodes[i].parent], iface);
    for (int nb : g_nodes[i].neigh)
      sr->AddHostRouteTo(g_lladdr[nb], iface);
    // Remove connected /64 route: otherwise LookupStatic in RouteInput
    // prefers it over the /128 parent route and NDs the sink directly.
    for (uint32_t r = 0; r < sr->GetNRoutes(); r++) {
      auto e = sr->GetRoute(r);
      if (e.GetDestNetwork() == Ipv6Address("fd00::") &&
          e.GetDestNetworkPrefix().GetPrefixLength() == 64) { sr->RemoveRoute(r); break; }
    }
  }
  // Static neighbour entries for all unit-disk neighbours (RPL parent/neighbour
  // knowledge proxy; ND multicast over lr-wpan otherwise drops forwarded packets
  // with DROP_ROUTE_ERROR in this setup).
  for (uint32_t i=0;i<N;i++) {
    Ptr<Ipv6L3Protocol> l3 = nodes.Get(i)->GetObject<Ipv6L3Protocol>();
    Ptr<NdiscCache> cache = l3->GetInterface(ifaces.GetInterfaceIndex(i))->GetNdiscCache();
    for (int nb : g_nodes[i].neigh) {
      for (Ipv6Address a : {g_addr[nb], g_lladdr[nb]}) {
        if (!cache->Lookup(a)) {
          auto* e = cache->Add(a);
          e->MarkReachable(devices.Get(nb)->GetAddress());
          e->MarkPermanent();
        }
      }
    }
  }
  for (uint32_t i=0;i<N;i++) {
    Ptr<LrWpanNetDevice> dev = DynamicCast<LrWpanNetDevice>(lrwpanDev.Get(i));
    g_shortAddr.push_back(dev->GetMac()->GetShortAddress());
    g_extAddr.push_back(dev->GetMac()->GetExtendedAddress());
    nodes.Get(i)->GetObject<Ipv6L3Protocol>()->AddMulticastAddress(
        Ipv6Address("ff02::1"), ifaces.GetInterfaceIndex(i));
  }
  // Traces
  for (uint32_t i=0;i<N;i++) {
    Ptr<LrWpanNetDevice> dev = DynamicCast<LrWpanNetDevice>(lrwpanDev.Get(i));
    dev->GetMac()->TraceConnectWithoutContext("MacTx", MakeBoundCallback(&MacTxCb, (int)i));
    dev->GetMac()->TraceConnectWithoutContext("MacRx", MakeBoundCallback(&MacRxCb, (int)i));
    dev->GetMac()->TraceConnectWithoutContext("MacPromiscRx", MakeBoundCallback(&MacPromiscRxCb, (int)i));
    dev->GetMac()->TraceConnectWithoutContext("MacTxDrop", MakeBoundCallback(&MacTxDropCb, (int)i));
    dev->GetMac()->TraceConnectWithoutContext("MacRxDrop", MakeBoundCallback(&MacRxDropCb, (int)i));
    dev->GetPhy()->TraceConnectWithoutContext("PhyRxEnd", MakeBoundCallback(&PhyRxEndCb, (int)i));
  }
  for (uint32_t i=0;i<N;i++) {
    Ptr<Ipv6L3Protocol> l3 = nodes.Get(i)->GetObject<Ipv6L3Protocol>();
    l3->TraceConnectWithoutContext("UnicastForward",
      MakeCallback(+[](const Ipv6Header& h, Ptr<const Packet> p, uint32_t iface){ ipForwarded++; }));
    l3->TraceConnectWithoutContext("Drop",
      MakeCallback(+[](const Ipv6Header& h, Ptr<const Packet> p, Ipv6L3Protocol::DropReason r, Ptr<Ipv6> ip, uint32_t iface){ ipDropped++; ipDropReason[(int)r]++; }));
  }
  // Sockets
  for (uint32_t i=0;i<N;i++) {
    Ptr<Socket> s = Socket::CreateSocket(nodes.Get(i), UdpSocketFactory::GetTypeId());
    s->Bind(Inet6SocketAddress(Ipv6Address::GetAny(), 9999));
    s->BindToNetDevice(devices.Get(i));
    s->Ipv6JoinGroup(Ipv6Address("ff02::1"));
    s->SetRecvCallback(MakeCallback(&Recv));
    g_sock.push_back(s);
    Ptr<Socket> bs = Socket::CreateSocket(nodes.Get(i), UdpSocketFactory::GetTypeId());
    bs->Bind(Inet6SocketAddress(Ipv6Address::GetAny(), 9998));
    bs->BindToNetDevice(devices.Get(i));
    bs->SetIpv6HopLimit(1);
    g_beaconSock.push_back(bs);
  }
  g_uni = CreateObject<UniformRandomVariable>(); g_uni->SetAttribute("Min",DoubleValue(0)); g_uni->SetAttribute("Max",DoubleValue(5));
  g_exp = CreateObject<ExponentialRandomVariable>(); g_exp->SetAttribute("Mean",DoubleValue(10.0));

  bool sync = (g_mode == "legacy-sync-fanout");
  for (uint32_t i=0;i<N;i++) {
    double beaconPhase = sync ? 5.0 : 5.0 + g_uni->GetValue();
    Simulator::Schedule(Seconds(beaconPhase), &SendBeacon, (int)i);
    if ((int)i == g_sink) continue;
    Simulator::Schedule(Seconds(30.0 + g_exp->GetValue()), &SendData, (int)i);
    double reportPhase = sync ? 31.5 : 30.0 + g_uni->GetValue();
    Simulator::Schedule(Seconds(reportPhase), &SendReport, (int)i);
  }
  Simulator::Stop(Seconds(g_dur + 5.0));
  Simulator::Run();
  Simulator::Destroy();

  uint32_t motes = N - 1;
  uint64_t tx=0,rx=0,txb=0,rxb=0,txd=0,rxd=0,phy=0,rxa=0,rxab=0;
  for (uint32_t i=0;i<N;i++) if ((int)i!=g_sink) {
    tx+=macTx[i]; rx+=macRx[i]; txb+=macTxBytes[i]; rxb+=macRxBytes[i];
    txd+=macTxDrop[i]; rxd+=macRxDrop[i]; phy+=phyRxEnd[i]; rxa+=macRxAddr[i]; rxab+=macRxAddrBytes[i];
  }
  double T = g_dur;
  double ecLegacy = 8.0 + 19.7 * (double)rxa / motes / T;                    // mC/s, legacy flat RX charge
  double ecAir = 8.0 + (17.4*(double)txb + 19.7*(double)rxab) * 8.0/250000.0 / motes / T;
  std::cout << "{"
    << "\"mode\":\"" << g_mode << "\",\"seed\":" << seed << ",\"dur\":" << T
    << ",\"n_motes\":" << motes
    << ",\"gen_data\":" << genData << ",\"del_data\":" << delData
    << ",\"pdr_data\":" << (genData? (double)delData/genData : 0)
    << ",\"gen_report\":" << genReport << ",\"del_report\":" << delReport
    << ",\"pdr_report\":" << (genReport? (double)delReport/genReport : 0)
    << ",\"gen_beacon\":" << genBeacon << ",\"del_beacon\":" << delBeacon
    << ",\"mean_delay_data_ms\":" << Mean(delayDataMs) << ",\"p95_delay_data_ms\":" << P95(delayDataMs)
    << ",\"mean_delay_report_ms\":" << Mean(delayReportMs)
    << ",\"ctrl_in_proxy\":" << (delData + delReport + motes)
    << ",\"ctrl_out_proxy\":" << motes
    << ",\"mac_tx_per_mote\":" << (double)tx/motes << ",\"mac_rx_per_mote\":" << (double)rx/motes
    << ",\"mac_tx_bytes_per_mote\":" << (double)txb/motes << ",\"mac_rx_bytes_per_mote\":" << (double)rxb/motes
    << ",\"mac_rx_addr_per_mote\":" << (double)rxa/motes << ",\"mac_tx_drop\":" << txd << ",\"mac_rx_drop\":" << rxd << ",\"phy_rx_end_per_mote\":" << (double)phy/motes
    << ",\"ip_forwarded\":" << ipForwarded << ",\"ip_dropped\":" << ipDropped << ",\"ec_legacy_mc_per_s\":" << ecLegacy << ",\"ec_airtime_mc_per_s\":" << ecAir
    << "}" << std::endl;
  return 0;
}
