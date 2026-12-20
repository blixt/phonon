import Foundation
import WebKit
import AppKit

// No window or activation. Use the OS WebKit, not a Playwright build.
let activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiatedAllowingIdleSystemSleep], reason: "Measure local speech synthesis")
let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
final class Listener:NSObject,WKScriptMessageHandler, WKNavigationDelegate {
 func userContentController(_ controller:WKUserContentController,didReceive message:WKScriptMessage){
  print(message.body);fflush(stdout)
  if message.body as? String == "done" {exit(0)}
 }
 func webView(_ view:WKWebView,didFailProvisionalNavigation navigation:WKNavigation!,withError error:Error){print(error);exit(1)}
}
let listener=Listener()
let config=WKWebViewConfiguration()
config.preferences.inactiveSchedulingPolicy = .none
config.websiteDataStore = .nonPersistent()
config.userContentController.add(listener,name:"result")
let web=WKWebView(frame:CGRect(x:0,y:0,width:900,height:640),configuration:config)
web.navigationDelegate=listener
if CommandLine.arguments.count>1 {
 web.load(URLRequest(url:URL(string:CommandLine.arguments[1])!))
} else {
 web.loadHTMLString("""
 <script>(async()=>{const r=x=>webkit.messageHandlers.result.postMessage(x);r(navigator.userAgent);r(String(!!navigator.gpu));try{r(String(await navigator.gpu?.requestAdapter()))}catch(e){r(String(e))}r('done')})()</script>
 """,baseURL:URL(string:"http://localhost"))
}
DispatchQueue.main.asyncAfter(deadline:.now()+1800){exit(2)}
app.run()
